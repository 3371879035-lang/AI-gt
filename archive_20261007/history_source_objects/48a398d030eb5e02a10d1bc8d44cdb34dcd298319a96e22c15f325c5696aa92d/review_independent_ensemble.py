"""Read actual batch40 ensemble mechanisms and retire unchanged negatives."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent
IDS=['E366_IndependentGatedEnsemble_MLP','E367_OpenIndependentEnsemble_MLP','E368_GatedMemberOnly_MLP',
     'E369_IndependentGatedEnsemble_Attention','E370_OpenIndependentEnsemble_Attention','E371_GatedMemberOnly_Attention']
def main():
    p=ROOT/'REVIEW_40.json'
    if p.exists():raise FileExistsError('Immutable review exists')
    rows=[];lookup={};pairs=[];ids=[]
    for e in IDS:
        for f in ['dev0','dev1']:
            v,c,a,row=read(e,f)
            np.testing.assert_allclose(np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0),
                 [v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
            assert np.array_equal(a['pred'][:,0],a['parent'][:,0]) and not v['outer_labels_used_for_selection']
            row.update(Iron_bitwise_equal=True,query_minus_fit_Time_MAE=v['metrics']['mae'][1]-v['train_metrics']['mae'][1],
                traces={s:dict(first=c[s][:2],last=c[s][-2:]) for s in ['selection','refit']},
                diagnostic_name_correction='fit_pair_absolute_error_correlation actually computes signed residual correlation corrcoef(pred-truth); numbers unchanged, not correlation of absolute errors')
            rows.append(row);ids.append(v['job_id']);lookup[e,f]=(v,c,a)
    for e,cs in [(IDS[0],IDS[1:3]),(IDS[3],IDS[4:6])]:
        for control in cs:
            for f in ['dev0','dev1']:
                v,c,a=lookup[e,f];b,bc,ba=lookup[control,f];pairs.append(dict(arm=e,fold=f,**contrast(v,b,a,ba)))
    assert all(q['delta']<0 for q in rows)
    save(p,dict(time=datetime.now(timezone.utc).isoformat(),batch=40,status='COMPLETE:12/12',observed=rows,exact_controls=pairs,
        findings=[
          'All12 still lose lawful W07. Coupled MLP -.545527/-.530868, member-only -.401578/-.450345; coupled Attention -.204914/-.356311, member-only -.237322/-.206779. No new champion,96.53 forecast or official gain established.',
          'Learned coupled gates beat fully-open ensemble MLP+.077166/+.136534 and Attention+.090332/+.053869. Aggregate objective loses member-only MLP-.143949/-.080523; Attention coupling mixed+.032408/-.149532. Generic joint ensemble risk is not a reliable mechanism win.',
          'Coupled MLP fits3.071/3.431seconds and queries6.245/5.869seconds. Fit ensemble error is substantially below its member errors with signed residual correlation~.29-.54, but this training complementarity fails to yield W07 query improvement. Coupled Attention fits4.055/4.419 and queries5.365/5.425. Do not extrapolate fit error cancellation to test performance.',
          'Coupled MLP keeps22/22/22/22active fields in bothfolds, Attention22/22/21/22. Member-only insteadlearns~9-12activefields/member withunion13. This is observed loss-of-sparsity under current joint objective, not proof every aggregateobjective is bad or an implementation error. Stop unchanged membercount/auxweight/fieldcost/temperature/seed rotation.',
          'Recorded fit_pair_absolute_error_correlation key is mislabeled: source computes correlation of signed residuals. Preserve original artifacts/values and record interpretation correction; model learning/evaluation is unchanged.',
          'Possible next mechanism, not implemented by this review: hard non-oblivious axis-aligned learned routing and affine leaf response, fit-local tree initialization, straight-through surrogate physical-risk gradients with exact frozen-routing/soft-routing controls and lawful OOF-residual origin. Prior batch10 already tested soft oblique oblivious partitions, so it must not be relaunched or called a new NODE direction.'
        ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirmation=True,official_scores_used=False))
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in ids:
        if jid not in reviewed:reviewed.append(jid)
    save(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=len(reviewed),newly_reviewed=12,all_below_W07=True,controls=pairs)))
if __name__=='__main__':main()
