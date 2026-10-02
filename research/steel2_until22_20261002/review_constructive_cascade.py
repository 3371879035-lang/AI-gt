from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_25.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E299_MLPLogConstructiveCascade','E300_SameCapacityFlatLogControl',
      'E301_AttentionLogConstructiveCascade','E302_PhysicalConstructiveControl','E303_OOFResidualConstructiveCascade')
    observed=[];new=[];lookup={};controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Time-only changed Iron')
            if v['selected_settings']['epochs']==0 and eid==ids[-1] and not np.array_equal(a['pred'],a['parent']):
                raise ValueError('Zero residual origin is not exact parent')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),mean_abs=float(np.abs(d).mean()))
            row['stages']=[];epoch=v['selected_settings']['epochs']
            for stage in ('selection','refit'):
                q=c[stage];selected=next(r for r in q if r['epoch']==epoch)
                if any(not 0<=r['active_modules']<=6 or not np.isfinite(r['fit_time_mae']) for r in q):raise ValueError('Invalid learning curve')
                row['stages'].append(dict(stage=stage,first=q[0],middle=q[len(q)//2],chosen=selected,last=q[-1],
                    phase_transitions=[r for i,r in enumerate(q) if i and r['phase']!=q[i-1]['phase']]))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:4]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=25,status='COMPLETE:15of15',observed=observed,exact_controls=controls,
      findings=[
       'ConstructiveMLPLog beats its same-final-graph flatcontrol on all3 folds by.103564/.058445/.166084 localpoints. Training mechanism matters: constructive selected prefixes5/3/4 at112/62/95epochs, flat all6 at62/40/47. This is not equal per-parameter updates or identical selected capacity. Mechanism advantage is real paired local evidence, not a matchedW07 or official gain.',
       'ConstructiveMLPLog still losesW07 .217132/.284588/.153865. OuterfitMAE4.15/4.51/4.21s versusquery5.40/5.24/5.07s. Flat later fit drops3.19/3.64/3.38 while innerselection deteriorates; bigger effective fit does not guarantee transfer. Retire unchanged sixstage/seed/epoch recipe, not all constructive learning ideas.',
       'Attention cascade losesMLP3/3 by.021316/.030219/.118806 andW07 .238447/.314808/.272671. Later Attention fit improves with addedmodules but inner worsens. No evidence to deepen unchanged generic Attention. Log versusphysicalconstructive is mixed(-.029541/+.008736/+.008658); physicalarm still belowW07 .187591/.293324/.162523.',
       'OOF residual constructive selects13/0/6 withW07 -.007937/0/-.002862. dev1epoch0is EXACT parent, no hidden median orfloat32shift. Laterfit residual learning worsensinnerselection; no robust candidate. Source contract fix happened before any scientific job.',
       'Next independent origin comes from primary authorGitHub xRFM: alternating exactLaplaceKRR and average gradientouter-product numerical featuremetric, with exactfixedidentity anddiagonal controls. Unlike earlier marginal-likelihood kernels or NCA, targets determine iterative predictor-gradientgeometry. Directlog/physical andlawfulOOFresidual origins test targetcoordinates andlearnable remainingstructure. This customglobalRFM has no tree/adaptivebandwidth/fullpaperclaim; unknown effect.'
      ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
          training_schedule_not_equal_parameter_updates=True,source_designed_by_Codex=True)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),new=len(new),control_deltas=[r['delta'] for r in controls])))

if __name__=='__main__':main()
