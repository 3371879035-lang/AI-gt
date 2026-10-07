"""Recompute scores from saved per-sample predictions; never trusts printed metrics alone."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from run_experiments import HERE,prepare,metrics


def main():
    folder=HERE/'experiments';records=[]
    for path in sorted(folder.glob('*.npz')):
        a=np.load(path);record=json.loads(path.with_suffix('.json').read_text());actual=metrics(a['true'],a['pred'])
        for key,val in actual.items():assert abs(record[key]-val)<1e-8,(path,key)
        assert len(set(a['ids']))==len(a['ids'])
        records.append(record)
    table=pd.DataFrame(records).sort_values(['case','month']);table.to_csv(folder/'metrics.csv',index=False)
    pivot=table.pivot(index='case',columns='month',values='score');pivot.to_csv(folder/'scores_by_month.csv')
    months=['2024-07','2024-08','2024-09','2024-10','2024-11'];base={m:np.load(folder/f'original_rate_{m}.npz') for m in months}
    candidates=[]
    for case in pivot.index:
        if case=='original_rate' or not all((folder/f'{case}_{m}.npz').exists() for m in months):continue
        for weight in [.25,.5,.75]:
            scores=[];gains=[]
            for m in months:
                b=base[m];p=(1-weight)*b['pred']+weight*np.load(folder/f'{case}_{m}.npz')['pred'];score=metrics(b['true'],p)['score'];scores.append(score);gains.append(score-metrics(b['true'],b['pred'])['score'])
            candidates.append({'case':case,'weight':weight,'months':months,'scores':scores,'gains':gains,'mean_gain':float(np.mean(gains)),'worst_gain':float(min(gains))})
    best=max(candidates,key=lambda r:r['mean_gain']);(HERE/'ensemble_comparison.json').write_text(json.dumps(candidates,indent=2))
    _,meta=prepare();blocks=[];segments=[];oracle=[]
    for m in months:
        b=base[m];other=np.load(folder/f"{best['case']}_{m}.npz")['pred'];p=(1-best['weight'])*b['pred']+best['weight']*other
        date=np.array(meta['reference_time'])[b['indices']];dates=np.array([s[:10] for s in date]);y=b['true']
        for day in np.unique(dates):
            keep=dates==day;blocks.append(np.r_[y[keep].sum(0),np.abs(y[keep]-b['pred'][keep]).sum(0),np.abs(y[keep]-p[keep]).sum(0)])
        err=np.abs(y-b['pred']);
        for label,mask in [('iron_below350',y[:,0]<350),('iron_350_to650',(y[:,0]>=350)&(y[:,0]<=650)),('iron_above650',y[:,0]>650)]:
            segments.append({'month':m,'segment':label,'count':int(mask.sum()),'iron_error_share':float(err[mask,0].sum()/err[:,0].sum()),'time_error_share':float(err[mask,1].sum()/err[:,1].sum())})
        rate=b['pred'][:,0]/b['pred'][:,1]
        oracle.append({'month':m,'NONDEPLOYABLE_DIAGNOSTIC_ONLY':True,'perfect_rate_score':metrics(y,np.column_stack([y[:,0]/y[:,1]*b['pred'][:,1],b['pred'][:,1]]))['score'],'perfect_time_score':metrics(y,np.column_stack([rate*y[:,1],y[:,1]]))['score']})
    blocks=np.array(blocks);rng=np.random.default_rng(20260919);gains=[]
    for _ in range(3000):
        z=blocks[rng.integers(0,len(blocks),len(blocks))].sum(0);gains.append(50*((z[2:4]-z[4:6])/z[:2]).sum())
    z=blocks.sum(0);pooled_gain=float(50*((z[2:4]-z[4:6])/z[:2]).sum());ci=np.quantile(gains,[.025,.975]).tolist()
    summary={'configurations':int(table.case.nunique()),'configuration_month_evaluations':len(table),'best_exploratory_five_month_blend':best,'pooled_gain':pooled_gain,'day_block_bootstrap_95_percent':ci,'bootstrap_note':'Exploratory and conditional on post-selection; not an unbiased confirmatory interval. Days sampled independently; longer autocorrelation may widen uncertainty.','new_official_score':None,'baseline_official_score_reported_by_user':83.3635,'original_csv_sha256':hashlib.sha256((HERE/'baseline_reproduction/result.csv').read_bytes()).hexdigest(),'promotion_decision':'NO_RELIABLE_BREAKTHROUGH; retain original official submission; do not call local improvements official scores'}
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2));pd.DataFrame(segments).to_csv(HERE/'error_segments.csv',index=False);(HERE/'oracle_diagnostic.json').write_text(json.dumps(oracle,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
