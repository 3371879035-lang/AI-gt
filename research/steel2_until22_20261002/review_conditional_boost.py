"""Record completed conditional scale controls; no winner selected by query."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_18.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E272_ConditionalLaplaceNaturalResidual','E273_ConditionalLaplaceEuclideanControl',
         'E274_FixedScaleLocationBoostControl','E275_IndependentConditionalLaplaceTime')
    observed=[];lookup={};new=[];controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);new.append(v['job_id']);lookup[eid,fold]=(v,a)
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            row['stages']=[]
            for stage in ('selection','refit'):
                t=c[stage]
                if any(bb['fit_laplace_nll']>aa['fit_laplace_nll']+1e-10 for aa,bb in zip(t,t[1:])):
                    raise ValueError('Recorded fit-only line search violates monotonicity')
                selected=min(t,key=lambda q:q['selection_time_mae']) if stage=='selection' else t[-1]
                row['stages'].append(dict(stage=stage,curve_rows=len(t),first=t[0],middle=t[len(t)//2],last=t[-1],
                    selected_or_refit_final=selected,rejected_steps=sum(q.get('accepted') is False for q in t)))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=18,status='COMPLETE:12of12; fast jobs completed during source/evidence preparation, no polling wait',
        observed=observed,exact_controls=controls,findings=[
            'Natural residual loses W07 -.005369/+.000813/-.001308. Euclidean and fixed-scale are also below indev0/dev2. Natural improves their dev0 by+.001852/+.002157, but only1/3 extra gain; dev1 one-step anddev2 zero-step chosen models produce identical medians. Scale learning is active on full inner curves, but no robust W07 gain.',
            'Fit NLL decreases16-28percent in residual inner paths while selection MAE deteriorates at long stages. Inner MAE correctly selects20/1/0 natural stages. No stale query selection or inactive conditional scale explanation. Retire unchanged scale/gradient recipe rather than rotate stage budget/depth/seeds.',
            'Direct conditional tree median learns strongly from global22second error to fit6.30-6.42seconds, but query95point-level and1.28-1.59points belowW07. Even fit is materially worse thanW07 Time; this piecewise-constant location representation is inadequate at the declared budget. Simply larger forest/longer boosting is not the chosen next hypothesis.',
            'Next actual representation change: locally affine leaf regressors with absolute-loss slope penalty, regions chosen on one current-fit half and coefficients estimated on the disjoint other half. Same partitions with reused structure labels versus honest labels control estimation reuse; constant-leaf control tests affine representation. This changes within-region functional approximation and label reuse, not another gradient/noise/epoch grid.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_holdout=True,official_scores_used=False)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=12)))

if __name__=='__main__':main()
