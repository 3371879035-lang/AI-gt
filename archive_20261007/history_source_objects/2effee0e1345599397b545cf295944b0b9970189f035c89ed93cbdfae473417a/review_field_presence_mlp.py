"""Record only the six completed field-presence MLP results; no waiting."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'REVIEW_39A.json'
    if out.exists():raise FileExistsError('Immutable review exists')
    rows=[];ids=[];lookup={};pairs=[]
    for eid in ['E361_LearnedFieldPresence_MLP','E362_FrozenStochasticFields_MLP','E363_OpenFields_MLP']:
        for f in ['dev0','dev1']:
            v,c,a,row=read(eid,f)
            assert np.allclose(np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0),[v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
            assert np.array_equal(a['pred'][:,0],a['parent'][:,0]) and v['outer_labels_used_for_selection'] is False
            row['Iron_bitwise_equal']=True;row['query_minus_fit_Time_MAE']=v['metrics']['mae'][1]-v['train_metrics']['mae'][1]
            row['trace']={s:dict(first=c[s][:2],last=c[s][-2:]) for s in ['selection','refit']}
            rows.append(row);ids.append(v['job_id']);lookup[eid,f]=(v,c,a)
    for f in ['dev0','dev1']:
        v,c,a=lookup['E361_LearnedFieldPresence_MLP',f]
        for control in ['E362_FrozenStochasticFields_MLP','E363_OpenFields_MLP']:
            b,bc,ba=lookup[control,f];pairs.append(dict(fold=f,**contrast(v,b,a,ba)))
    zeros=[]
    for f in ['dev0','dev1']:
        d=lookup['E361_LearnedFieldPresence_MLP',f][1]['refit'][-1]['chosen_checkpoint_gate_diagnostics']
        zeros.append(set(i for i,z in enumerate(d['deterministic_gate']) if z==0))
    assert all(q['delta']<0 for q in rows)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),batch=39,
        status='PARTIAL: six MLP pilots finished during independent work; Attention not judged here',
        observed=rows,exact_controls=pairs,common_deleted_field_positions=sorted(zeros[0]&zeros[1]),
        findings=[
            'Learned-field MLP improves frozen-stochastic control+.887442/+.679766 and fully-open+.286094/+.146580. All six still lose matching W07; learned -.376502/-.577204. This is useful structural learning evidence, not a new champion or official gain.',
            'Current-fit refits actually select12/14 active deterministic fields from22, with10/11 fully-open, expected counts12.649/14.042; eight deleted positions agree across these two reused folds. This shows real learned structural deletion, not a fixed mask, a feature-causality proof, or independent confirmation.',
            'Learned Time fit3.817/3.534s and query5.808/5.987s leave gaps1.991/2.453s. Open controls fit3.476/4.185s, query6.548/6.360s. Learned structures select118/135 epochs versus75/60open: the matched inner-selection policy differs in chosen budget. Stochastic control is itself a poor fit, so beating it alone would be insufficient; beating open is the stronger mechanistic signal.',
            'Do not continue a field-cost/temperature/seed grid. Four Attention pilots are in the same frozen batch and their genuine task curves/control must be read separately; pending training is not failure.',
            'Possible next mechanism, NOT implemented or queued here: independent field-gated ensemble bodies with fit-local bootstrap member objectives and a final physical ensemble risk, rather than one dense gated head. Current single-model fit-query gap and the existing strong W07 ensemble motivate addressing variance together with learned input structure. Earlier shared-body BatchEnsemble and warm fixed-lineage member objectives were tested; this hypothesis must explicitly isolate independent bodies/gates versus fully-open ensemble, not rename those recipes or claim ensemble gain before measurement.'
        ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirmation=True,official_scores_used=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in ids:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(newly_reviewed=len(ids),reviewed=len(ledger),controls=pairs,
        rows=[dict(job=q['job_id'],delta=q['delta'],fit=q['train_metrics']['mae'][1],query=q['metrics']['mae'][1]) for q in rows],
        common_deleted_positions=sorted(zeros[0]&zeros[1]))))

if __name__=='__main__':main()
