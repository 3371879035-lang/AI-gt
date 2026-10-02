from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent
def main():
    dest=ROOT/'REVIEW_28.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E314_RobustNTPLogMSE','E315_RobustNTPPhysicalL1','E316_FixedInputScaleControl','E317_UnclippedRobustControl','E318_RobustNTPOOFResidual')
    observed=[];new=[];lookup={};controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            row['stages']=[dict(stage=stage,curves=c[stage],chosen=c[stage][v['selected_settings']['epochs']]) for stage in ('selection','refit')]
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:4]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=28,status='COMPLETE:15of15',observed=observed,exact_controls=controls,findings=[
      'NewdenseNTP inputconditioning really helps: logMSE learnedscale beats fixedscale3/3 .418141/.489862/.074715; smoothclip versus unclipped gains2/3 .229234/.096226/-.055545. These are matched mechanism gains, not W07 gains. LogMSE losesW07 .327041/.344053/.633809. PhysicalL1 objective comparison is mixed; L1 losses .687825/.333210/.521031.',
      'Optimization memorizes fit: finalinnerMSETimeMAE .008-.014s yet innerquery6.13-6.37s; finalL1fit .026-.030s/query6.02-6.07s. SelectedMSEepochs21/16/27 stillquery5.68/5.39/6.29s versusfit4.35/4.66/4.20. Capacity/learningrate/lateepoch noise-fit is not a breakthrough or argument to sweep the same recipe.',
      'PhysicalOOFresidual chooses3/1/6 and W07-.004547/+.000339/-.013013. Latefit residual~.007s versus query5.01-5.52 demonstrates learned memorization rather than missing execution. Exactzero residual initializer remains lawfulparent; no robust candidate.',
      'Next substantive origin shifts to dedicatedIron modeling plus one independentTime arm: fit-local lineartrend followed by native ordered symmetric-tree boosting of deviations. Compare plain boosting under identicaltrend/structure, median-risk coordinate supervision, and lawfulOOFparentresidual. These task-local permutations are algorithmic sample order, never fictitious sample chronology. Existing ordinaryglobalNN/kernel/forest negatives do not establish this orderedboosting/trend estimator already failed on these exactfolds.',
      'A fittrend uses currentfitlabels and therefore orderedboosting of its in-fit residuals is not fully label-independent/unbiased end-to-end. No query/official labels enter trend/gradients; do not claim the complete orderedboosting theoretical guarantee for this custom composition.'
      ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_RealMLP=False)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=len(new))))
if __name__=='__main__':main()
