from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from distribution_forest import DistributionForestModel
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_21.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E282_CDFForestMixtureMedian','E283_SameCDFMeanReadoutControl',
         'E284_PointSplitMixtureMedianControl','E285_CDFForestOOFResidual')
    observed=[];lookup={};controls=[];new=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),mean_abs=float(np.abs(d).mean()))
            row['stages']=[]
            for stage in ('selection','refit'):
                t=c[stage];row['stages'].append(dict(stage=stage,first=t[0],middle=t[len(t)//2],last=t[-1],
                    chosen=t[v['selected_settings']['epochs']]))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:3]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,**contrast(v,b,a,ba)))
        ma=DistributionForestModel.load(ROOT/'artifacts'/v['job_id']/'model.pt')
        b,_=lookup[ids[1],fold];mb=DistributionForestModel.load(ROOT/'artifacts'/b['job_id']/'model.pt')
        for m,n in zip(ma.members,mb.members):
            if not np.array_equal(m['sample'],n['sample']) or not np.array_equal(m['tree'].tree_.threshold,n['tree'].tree_.threshold):
                raise ValueError('Mean control changed common-prefix partitions')
        controls.append(dict(fold=fold,common_refit_prefix=len(list(zip(ma.members,mb.members))),
            actual_CDF_mean_tree_thresholds_and_subsamples_bitwise_equal=True,
            differing_selected_prefixes_allowed=True))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=21,status='COMPLETE:12of12',
        observed=observed,exact_controls=controls,findings=[
            'Mixture CDF median improves same-CDF mean on3/3(.016821/.053848/.109290points), actual common refit trees/subsamples bitwise equal. Inner selected prefix differs dev1(10versus9); this is a real readout/control benefit, not a competition candidate.',
            'CDF versus scalar point-split median is mixed(-.109240/-.116298/+.078067). DirectCDFmedian losesW072.77/2.69/3.10points, with queryTimeMAE11.37-12.58s and estimation-self-excluded fit9.26-9.76s. Full row fields and distributional splits still underfit target relation; not an inactive or failed implementation.',
            'Residual CDF chooses zero trees onallthree inner selections: fit-estimation errors improve along32trees but selectionMAE worsens. Outer outputs are exactly current-fit residual median shifts and lose2/3folds. Do not keep depth/count/threshold/seed tuning this failed mechanism.',
            'Next origin changes from piecewise local conditional distributions and suppressed global residual covariance to a sparse implicit rational equation. Learn denominator-linked response-feature terms, bounded positive denominator and physicalL1 reweighting with exact polynomial/no-denominator control. This models global ratios rather than a larger distribution forest or an arbitrary deeper Attention network.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
            fit_scores_not_independent_even_with_estimation_self_exclusion=True)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=12)))

if __name__=='__main__':main()
