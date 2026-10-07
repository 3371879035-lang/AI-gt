from pathlib import Path
from datetime import datetime, timezone
import json, numpy as np
from controller import save
from review_expert_complete import read, contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_27.json'
    if dest.exists(): raise FileExistsError('Immutable review exists')
    ids=('E309_RankedSemiPermeableQuantilePC','E310_RankedNoInferenceControl',
         'E311_RankedFullAttentionControl','E312_CanonicalMaskOrderControl','E313_RankedOOFResidualJointPC')
    observed=[];lookup={};new=[];controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]): raise ValueError('Iron changed')
            row['stages']=[]
            for stage in ('selection','refit'):
                q=c[stage];e=v['selected_settings']['epochs']
                for t in q:
                    energy=t['joint_energy_trajectory']
                    if any(b>a+1e-7 for a,b in zip(energy,energy[1:])): raise ValueError('Energy ascent')
                    if t['minimum_quantile_gap']<=0: raise ValueError('Unordered quantiles')
                row['stages'].append(dict(stage=stage,curves=q,chosen=q[e],energy_order_valid=True))
            row['same_checkpoint_steps']=v['same_checkpoint_steps']
            row['parent_exact']=bool(np.array_equal(a['pred'],a['parent']))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:4]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=27,status='COMPLETE:15of15',observed=observed,exact_controls=controls,
      findings=[
       'All15 outcomes are below matchedW07. Rankedsemi-permeablePC loses .504069/.424439/.323484points; no-inference .402127/.237911/.280120. PCtraining loses its exactly initialized no-inference consistency control3/3 by .101942/.186528/.043364. Do not call descent or learned informationranking predictive improvement.',
       'Rankedmask versus fullAttention is mixed: -.197257/-.037033/+.212384. Versus canonicalorder is -.088594/-.050788/+.118242. Currentfit MI and its rank rebuild really change, but they do not establish beneficial information shielding or causal feature importance. No seed/rank/depth/step sweep of this recipe.',
       'AttentionfitTimeMAE2.92/4.68/4.09s versus query6.14/5.60/5.50; laterinnerfit improves while innerselection deteriorates. Quantile gaps stay positive, bothjoint states move, and recorded energy descends. SamecheckpointK3minusK0 -.002499/+.004335/+.017257 is diagnostic only; it cannot choose deploymentK or replace trained mechanism controls.',
       'OOFresidual chooses3/1/14 and losesW07 .002041/.000484/.010487. SamecheckpointPC improves its K0 on3/3 but remains below parent; realstateactivity is insufficient. Residualzero initialization is exactparent, so these losses are not the earlier unlearned fitmedian shift artifact.',
       'Next distinct origin: primary RealMLP standalone code uses fit-only robust smooth clipping, trainable input scaling, neural-tangent parameterized dense layers, Mish, separate parameter learning rates and a fixed log-periodic schedule. Replace small packet Attention and quantile-PC objectives with this from-scratch dense learning recipe; isolate clipping/scaling and physicalL1 versus logMSE in same-capacity controls. This is not tuning the failed rankedAttention.'
      ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_ExcelFormer=False)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger: ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),new=len(new),controls=[v['delta'] for v in controls])))
if __name__=='__main__': main()
