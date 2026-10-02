"""Aggregate paired depth evidence with representative curves and hash binding."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

ROOT=Path(__file__).resolve().parent

def main(prefix):
    reports=[]
    for path in sorted((ROOT/'results').glob(prefix+'*.json')):
        r=json.loads(path.read_text('utf-8'))
        curve_path=Path(r['curves_path']);c=json.loads(curve_path.read_text('utf-8'))
        representative={}
        for stage in ('selection','refit'):
            all_rows=c[stage]
            parts=sorted({x.get('stage',x.get('target','Time')) for x in all_rows})
            representative[stage]={}
            for part in parts:
                rows=[x for x in all_rows if x.get('stage',x.get('target','Time'))==part]
                if r['selected_settings'].get('target_specific_internal_selection'):
                    selected_epoch=r['selected_settings']['target_epochs'][['Iron','Time'].index(part)]
                else:
                    selected_epoch=r['selected_settings']['epochs'] if part=='Time' else r['selected_settings'].get('auxiliary_epochs',0)
                picks=[*range(min(2,len(rows))),*[i for i,x in enumerate(rows) if x['epoch']==selected_epoch],*range(max(0,len(rows)-2),len(rows))]
                representative[stage][part]=[rows[i] for i in sorted(set(picks))]
        reports.append(dict(job_id=r['job_id'],source_hash=r['source_hash'],
            result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            curves_sha256=hashlib.sha256(curve_path.read_bytes()).hexdigest(),
            delta_vs_matched_W07=r['score_delta_vs_same_local_parent'],
            outer_Time_WMAPE=r['metrics']['wmape_time'],fit_Time_WMAPE=r['train_metrics']['wmape_time'],
            outer_Iron_WMAPE=r['metrics']['wmape_iron'],fit_Iron_WMAPE=r['train_metrics']['wmape_iron'],
            inner_Iron_WMAPE=r['selection_metrics']['wmape_iron'],
            inner_Time_WMAPE=r['selection_metrics']['wmape_time'],selected_settings=r['selected_settings'],
            diagnostics={k:c.get(k) for k in ('selection_diagnostics','refit_diagnostics')},
            representative_curves=representative))
    isolation=[]
    if prefix=='INNOV_':
        for fold in ('dev0','dev1'):
            a=ROOT/'artifacts'/('INNOV_F0_TimeOnly_'+fold)/'predictions.npz'
            b=ROOT/'artifacts'/('INNOV_F2_DetachedInnovation_'+fold)/'predictions.npz'
            if a.exists() and b.exists():
                with np.load(a,allow_pickle=False) as u, np.load(b,allow_pickle=False) as v:
                    isolation.append(dict(fold=fold,entire_deployed_prediction_bitwise_equal=bool(np.array_equal(u['pred'],v['pred']))))
    evidence=dict(results=reports,isolation=isolation,local_only=True,development_reused=True,official_scores_used=False)
    (ROOT/'reviews'/(prefix+'DEPTH_EVIDENCE.json')).write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n','utf-8')
    for row in reports:
        slim={k:row[k] for k in ('job_id','delta_vs_matched_W07','outer_Time_WMAPE','fit_Time_WMAPE','inner_Time_WMAPE')}
        slim['selection']={k:row['selected_settings'].get(k) for k in
            ('epochs','target_epochs','auxiliary_epochs','auxiliary_ready','auxiliary_enabled')}
        if prefix=='DATA_':
            slim.update({k:row[k] for k in ('outer_Iron_WMAPE','fit_Iron_WMAPE','inner_Iron_WMAPE')})
        slim['diagnostics']=row['diagnostics']
        slim['representative_curves']=row['representative_curves']
        if prefix in ('FULL_','PAIR_','WORLD_'):
            compact={}
            for stage,parts in slim['representative_curves'].items():
                compact[stage]={}
                for part,rows in parts.items():
                    compact[stage][part]=[]
                    for item in rows:
                        q=dict(item);u=q.get('update')
                        if u:q['update']={**{k:v for k,v in u.items() if k!='trials'},'trial_count':len(u.get('trials',[]))}
                        compact[stage][part].append(q)
            slim['representative_curves']=compact
        print(json.dumps(slim,ensure_ascii=False))
    if isolation:print(json.dumps(dict(isolation=isolation)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prefix',choices=['EXP_','INNOV_','FULL_','PAIR_','WORLD_','DATA_']);main(p.parse_args().prefix)
