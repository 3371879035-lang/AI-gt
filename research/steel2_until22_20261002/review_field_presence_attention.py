"""Immutable completion review of the four field-presence Attention pilots."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'REVIEW_39B.json'
    if out.exists():raise FileExistsError('Immutable review exists')
    rows=[];ids=[];lookup={};pairs=[]
    for eid in ['E364_LearnedFieldPresence_Attention','E365_OpenFields_Attention']:
        for f in ['dev0','dev1']:
            v,c,a,row=read(eid,f)
            np.testing.assert_allclose(np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0),
                [v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
            assert np.array_equal(a['pred'][:,0],a['parent'][:,0]) and not v['outer_labels_used_for_selection']
            row['Iron_bitwise_equal']=True
            row['query_minus_fit_Time_MAE']=v['metrics']['mae'][1]-v['train_metrics']['mae'][1]
            row['trace']={}
            for s in ['selection','refit']:
                z=c[s];d=z[-1]['chosen_checkpoint_gate_diagnostics']
                row['trace'][s]=dict(first=z[:2],last=z[-2:],chosen_checkpoint=d)
            rows.append(row);ids.append(v['job_id']);lookup[eid,f]=(v,c,a)
    for f in ['dev0','dev1']:
        v,c,a=lookup['E364_LearnedFieldPresence_Attention',f]
        b,bc,ba=lookup['E365_OpenFields_Attention',f]
        pairs.append(dict(fold=f,**contrast(v,b,a,ba)))
    assert all(q['delta']<0 for q in rows)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),batch=39,status='COMPLETE:10/10 read across39A/39B',
        observed=rows,exact_controls=pairs,findings=[
          'Learned field Attention improves its fully-open counterpart by+.307131/+.028724 local points; still loses lawful same-fold W07 by-.300741/-.390329. It genuinely learns the task rather than the preceding Jacobian-penalty collapse. No official gain or submission superiority is established.',
          'Learned Attention fits4.328/4.930s and queries5.613/5.512s; open fits4.801/4.893s and queries6.406/5.585s. Inner-selected epochs156/102 versus58/36: controls match initialization and selection policy, not selected optimization duration. All deployed Iron columns equal the parent exactly.',
          'Both backbones now support learning input presence rather than fixed masks, yet a single learned sparse predictor has not matched W07. Next test distinct independent gated bodies with fit-local Poisson-bootstrap member learning and a physical ensemble-risk gradient; fully-open and member-only ensemble controls are mandatory. This was only a hypothesis in39A and is not implemented by this review.',
          'Retire unchanged field-cost/temperature/seed sweeps. Do not equate field deletion, training improvement or known-history replay with accuracy, causal discovery, independent-world confirmation, or complete autonomous source research.'
        ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirmation=True,official_scores_used=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in ids:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(newly_reviewed=4,reviewed=len(ledger),controls=pairs,
        rows=[dict(job=q['job_id'],delta=q['delta'],fit=q['train_metrics']['mae'][1],query=q['metrics']['mae'][1],
                   active=q['trace']['refit']['chosen_checkpoint']['deterministic_active_fields']) for q in rows])))

if __name__=='__main__':main()
