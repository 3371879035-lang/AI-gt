"""Preserve incomplete convex solves and actual same-basis controls."""
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent
def main():
    if (ROOT/'REVIEW_30.json').exists():raise FileExistsError('Immutable review exists')
    ids=('E324_WarmMemberPhysicalLAD','E325_WarmMemberRidgeControl','E326_Frozen13ExpertControl','E327_WarmMemberLADMean','E328_WarmOOFResidualLAD')
    observed=[];controls=[];lookup={};curves={};jobs=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold)
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]) or v['same_checkpoint_steps']:raise ValueError('Wrong other-target/PC evidence')
            row['Iron_bitwise_parent']=True;row['stages']={}
            for stage in ('selection','refit'):
                q=c[stage][0];heads=[]
                for member in q['member_optimizer_traces']:
                    t=member['trace'];heads.append(dict(expert=member['expert'],features=member['features'],count=len(t),representative=[t[i] for i in sorted(set([0,min(1,len(t)-1),min(10,len(t)-1),min(50,len(t)-1),len(t)-1]))]))
                row['stages'][stage]=dict(fit_mae=q['fit_Time_mae'],target_scale=q['fit_target_scale'],heads=heads)
            d=a['pred'][:,1]-a['parent'][:,1];row['motion']=dict(mean=float(d.mean()),absolute=float(abs(d).mean()),std=float(d.std()))
            observed.append(row);jobs.append(v['job_id']);lookup[eid,fold]=(v,a);curves[eid,fold]=c
    for fold in ('dev0','dev1','dev2'):
        for stage in ('selection','refit'):
            if curves[ids[0],fold][stage][0]['member_optimizer_traces']!=curves[ids[3],fold][stage][0]['member_optimizer_traces']:raise ValueError('Mean control changed fitted heads')
        for base in ids[1:4]:
            v,a=lookup[ids[0],fold];b,ba=lookup[base,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(ROOT/'REVIEW_30.json',dict(time=datetime.now(timezone.utc).isoformat(),batch=30,status='COMPLETE:15 actual outcomes, finite ADMM cap retained',observed=observed,exact_controls=controls,
        findings=[
            'Member LAD below W073/3 -.016340/-.006725/-.003440; beats frozen13subset only2/3 +.001712/-.004487/+.003284. Frozen13subset itself loses full W07 .018051/.002237/.006724. Do not call subset gains W07 gains.',
            'Same-basis ridge versus W07 -.017470/+.003353/+.000919; mean-LAD -.018054/-.002950/-.000702. OOF-LAD -.010455/-.012303/+.006363. No consistent gain or new submission candidate. Mean control has identical head optimization trajectories to median, verified both stages/allfolds.',
            'All 234 LAD head-stage fits (3 LAD recipes*3folds*2stages*13heads) reach200 without declared convergence. Objectives improve and coefficients/output change, but primal max~.0139-.0191 and dual~.0363-.0635 remain above tolerances. Small stationarity3-5e-5 alone is insufficient. Results are completed finite-budget estimators, not exact LAD optima or proof the entire convex-readout family fails. Do not label this query leakage, a crashed training job, or quietly erase the cap.',
            'Next changes to actual support-selection learning: exact native HiGHS LP for absolute risk plus sparse L1 readout coefficients, compared with zero-penalty dense absolute-risk control, prediction-only basis, lawful OOF residual origin and raw Time basis. This changes the quadratic penalty to sparsity and uses LP primal/dual certificates; it is NOT an exact re-solve of the old quadratic objective or just a larger ADMM budget. Current-fit expert bases/protocol remain lawful. Failed/nonoptimal LPs fail closed and are technical evidence, not predictive results.',
            'Owned daemon PID16676 disappeared after all384 outcomes completed. Exact PID/time/exe/command inventory found no matching daemon or live own worker; dated logs empty. Cause unknown. Restored once to PID2228 with detached hidden/new-group flags, no other process signalled and no duplicate training.'
        ],LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True,full_Dream_RSI_RRSI=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in jobs:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=len(jobs))))
if __name__=='__main__':main()
