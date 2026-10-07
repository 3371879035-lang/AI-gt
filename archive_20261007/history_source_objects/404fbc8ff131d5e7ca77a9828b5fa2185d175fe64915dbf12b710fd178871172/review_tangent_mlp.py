"""Immutable partial review: read finished MLP arms, leave Attention unresolved."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'REVIEW_38A.json'
    if out.exists():raise FileExistsError('Immutable review exists')
    rows=[];pairs=[];ids=[];lookup={}
    for eid in ['E357_TangentSpecialized_MLP','E358_TangentMLP_TaskOnly']:
        for fold in ['dev0','dev1']:
            v,c,a,row=read(eid,fold)
            wm=np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0)
            assert np.allclose(wm,[v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
            assert np.array_equal(a['pred'][:,0],a['parent'][:,0])
            assert v['outer_labels_used_for_selection'] is False
            row['Iron_bitwise_equal']=True
            row['query_minus_fit_Time_MAE']=v['metrics']['mae'][1]-v['train_metrics']['mae'][1]
            row['trace']={stage:dict(first=c[stage][:2],last=c[stage][-3:]) for stage in ['selection','refit']}
            rows.append(row);ids.append(v['job_id']);lookup[eid,fold]=(v,c,a)
    for fold in ['dev0','dev1']:
        v,c,a=lookup['E357_TangentSpecialized_MLP',fold]
        b,bc,ba=lookup['E358_TangentMLP_TaskOnly',fold]
        assert c['selection'][0]==bc['selection'][0] and c['refit'][0]==bc['refit'][0]
        d=c['refit'][-1]['chosen_checkpoint_fit_attribution']
        bd=bc['refit'][-1]['chosen_checkpoint_fit_attribution']
        pairs.append(dict(fold=fold,**contrast(v,b,a,ba),
            initialized_diagnostics_identical=True,
            selected_epochs=[v['selected_settings']['epochs'],b['selected_settings']['epochs']],
            selected_fit_attribution=d,control_selected_fit_attribution=bd,
            Jacobian_L1_ratio=d['latent_numeric_gradient_L1']/bd['latent_numeric_gradient_L1'],
            cosine_ratio=d['latent_pair_absolute_cosine']/bd['latent_pair_absolute_cosine'],
            head_norm_ratio=d['head_weight_L2']/bd['head_weight_L2']))
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),batch=38,
        status='PARTIAL: four MLP results read; four Attention outcomes not judged here',
        observed=rows,exact_controls=pairs,findings=[
            'Specialized MLP improves task-only control +.003462/+.066299 local points, but loses matching W07 -.773761/-.653060. This is real mechanism evidence and not a champion or official gain.',
            'Fit numerical-Jacobian L1 ratios .543/.611 and pair cosine .352/.429 demonstrate active specialization/diversity; head norms rise1.586/1.625, so latent scaling compensation is possible. Do not equate small Jacobians with physical causal mechanisms or query improvement.',
            'Specialized fit TimeMAE3.766/4.402s versus query6.835/6.180s leaves gaps3.070/1.778s; query exceeds W07 by2.000/1.661s. Controls fit3.944/3.847s versus query6.844/6.349s. Inner selections choose64/48 versus52/67 epochs; this contrast is the same checkpoint-selection policy, not an equal-selected-epoch comparison.',
            'No same-checkpoint K-step evidence exists for this model, which has no PC inference. Attention is still unresolved in this partial record and will receive its own review, not be extrapolated from MLP.',
            'Do not rotate latent penalty/width/unit/seed settings. A different hypothesis is whole-field structural selection under the physical task objective: hard-concrete field-presence variables can eliminate nuisance inputs rather than shrink arbitrary hidden-unit gradients. Matching frozen-stochastic and fully-open controls will distinguish learned deletion from generic input noise. This is a hypothesis, not known accuracy.'
        ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirmation=True,official_scores_used=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in ids:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(newly_reviewed=len(ids),reviewed=len(ledger),controls=pairs)))

if __name__=='__main__':main()
