from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_19.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E276_DisjointAffineTimeForest','E277_AdaptiveReuseAffineControl',
         'E278_DisjointConstantLeafControl','E279_DisjointAffineResidualForest')
    observed=[];lookup={};controls=[];new=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            row['stages']=[]
            for stage in ('selection','refit'):
                t=c[stage];lp=[a for b in t for a in b['leaf_optimization']]
                if any(a.get('success') is False or a.get('max_constraint_violation',0)>1e-6 for a in lp):
                    raise ValueError('Invalid leaf optimization')
                chosen=min(t,key=lambda a:a['selection_time_mae']) if stage=='selection' else t[-1]
                row['stages'].append(dict(stage=stage,first=t[0],middle=t[len(t)//2],last=t[-1],selected=chosen,
                    optimized_leaves=len(lp),max_constraint_residual=max([a.get('max_constraint_violation',0) for a in lp]or[0]),
                    leaf_estimation_rows=[min([a['rows'] for a in lp]or[0]),max([a['rows'] for a in lp]or[0])]))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=19,status='COMPLETE:12of12; jobs finished during documentation, not polling',
        observed=observed,exact_controls=controls,findings=[
            'Affine leaves improve same-partition constant medians by1.09/1.19/1.57 points but loseW07 by1.67/1.71/1.89. FitTimeMAE8.37-8.46s is also far worse than the matchedparent. This changes useful representation relative to its control without making a candidate.',
            'Disjoint-label estimation versus reused structure labels is mixed(-.052894/+.009103/-.002508) and neither winsW07. All leafLPs optimal with residuals around1e-13; solver infeasibility/inactive affine learning is not the explanation. No depth/count/penalty/seed sweep.',
            'Residual affine labels select4/0/0 members; W07-.052167/+.000385/-.001308. Stronger local coefficient estimates harm transfer. Broad local region models on rawTime are insufficient; earlier warmRBF residual geometry fits noise locally.',
            'Next change: global nonlocal linear covariance in fit-bound frozen neural hidden functions. Exact eigenspectrum empirical-Bayes posterior learns signal/noise without query labels. Compare same warm feature origin and physicalOOF residual transform with old RBF; add raw-field linear evidence control. This changes function-space support/locality, not a RBF length/noise grid or a new deep network.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_holdout=True,official_scores_used=False)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=12)))

if __name__=='__main__':main()
