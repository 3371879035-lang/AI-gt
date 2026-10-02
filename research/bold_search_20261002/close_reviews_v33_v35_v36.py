"""Root closeout after completed independent audits, with explicit reconstruction scope."""
from common import ROOT,read,write,sha

NOTES={
 'arithmetic_origin_v33':[
  'Frozen winner versus actual strong local ancestor: [-0.0004616521005,0,-0.00366058474675], mean -0.00137407894909. +0.0002441513 versus weaker T2 is not strong gain.',
  'Time late FIT rises while inner declines; two early positive own-inner signals fail frozen outer. Independent direct FIT and inner are both mixed and weaker than strong parent; not proven solely overfit.',
  'Numeric/second-stream/prompt parameters, real routing and gradients change; numeric PC lowers energy. Exp saturation and new prediction floor fractions are zero. Complete FIT trajectories/events/tensors and saved inference rebuilt exactly.',
  'All observed replay terminal bests match; no policy uplift or calibrated noise floor. No promotion/new ZIP or rescue by prompt width/depth/seed/epochs.'
 ],
 'whole_support_origin_v35':[
  'Inner-frozen winner versus strong [-0.0001120543968,0,-0.0477950330248], mean -0.0159690291405. Dev2 static dual inner +0.00576656 fails outer -0.04779503.',
  'Models trained with conditional-head deleted risk reach high in-sample FIT scores (~98.8-99.3 for direct/dual), while completed inner drops to ~92.4-94.9; Time inner also falls. Those FIT metrics are NOT independent delete-one validation scores.',
  'Exact head delete-one equations do not delete the row label from the encoder trained across FIT. All learned Time/dual branches select zero; fixed basis helps only one inner fold. More exposure does not fix that risk protocol.',
  'All saved artifacts, identities, selected states and metrics independently audited; nine predeclared full trajectories rebuilt exactly, NOT all trajectories. Real encoder/attention updates and finite leverage are present.',
  'Actual V30 full-trajectory controls pass; legacy V28 field spelling was a metadata template error, not a V28 control. No failed training counted as model evidence.',
  'No new candidate, no outer reselection, no ridge/seed/epoch rescue. This actual evidence motivated source/estimator role separation V36.'
 ],
 'role_origin_v36':[
  'Frozen winner versus strong [-0.0185672379546,0,-0.0679851165390], mean -0.0288507848312. Dev2 dual inner +0.0216042533 became negative outer; not promotable.',
  'All nine same-production-source self/disjoint pairs have exactly equal full source events and checkpoint tensors. Other-role head estimation improves completed inner relative to self by Time +0.041793/+0.094238/+0.142053, dual +0.226185/+0.258768/+0.299348 and direct +0.358530/+0.464714/+0.189615.',
  'Thus label-role separation reduced late fitting excess versus its matched weak control, but independent direct completed FIT ~94.8-95.0 and inner ~93.1-93.2 are still far below strong T2/forest. Not proven only overfitting or a scale change cure.',
  'The raw-target encoder source is genuinely label-isolated from the other role; T2 upstream residual parent is NOT end-to-end label-role honest. Saved heads independently recomputed from their actual role, normalization/units/source IDs checked.',
  'All artifacts/saved inference/metrics valid; nine predetermined full trajectories rebuilt, not all trajectories. All actual source-pair trajectories compared. Audit launch wrapper KeyError repaired as metadata, no duplicated training/audit or changed frozen source.',
  'No promotion/new ZIP, no outer role/step/mix reselection, no same-recipe seed/width/step rescue. New V37 instead adapts the encoder on support and trains its initialization through the held FIT-role loss; prior evening V17 adapted only a local head.'
 ]}
counts={'arithmetic_origin_v33':86,'whole_support_origin_v35':98,'role_origin_v36':80}
reg=read(ROOT/'PHASES_REVIEWED.json')
for name in counts:
 p=ROOT/name;f=read(p/'FEEDBACK_REVIEW.json');c=read(p/'REPRESENTATIVE_CURVES_REVIEW.json')
 assert read(p/'AUDIT_COMPLETED.json')['complete'] and f['all_checks_passed']
 assert len(f['evidence'])==f['completed_unique_jobs']==counts[name]
 assert len(read(p/'reviewed_jobs.json')['reviewed'])==counts[name]
 for e in f['evidence']:
  assert e['source_data_model_prediction_hashes_valid'] and e['saved_inference_exact']
  assert sha(p/'results'/e['id']/'RESULT.json')==e['result_sha256']
 if name=='arithmetic_origin_v33':
  assert c['all_actual_FIT_trajectories_and_tensors_exact']
 else:
  assert c['all_saved_artifacts_audited'] and c['representative_full_trajectory_count']==9
 rows=c.get('all_new_curves',c.get('all_neural_curves',[]));summaries=[]
 for row in rows:
  if name=='arithmetic_origin_v33' and row['method']!='arithmetic_attention':continue
  cs=row['curves'];z=cs[-1]
  summaries.append(dict(job=row['job'],stage=row['stage'],selected=row.get('steps',row.get('selected')),
   FIT_inner_checkpoints=[dict(step=a['step'],FIT=a['training'],inner=a.get('selection')) for a in cs],
   completed_scalar_diagnostics={k:v for k,v in z.items() if isinstance(v,(int,float,bool)) and
    any(s in k for s in ('movement','energy','floor','saturation','leverage'))},
   actual_exposures=row.get('actual_FIT_row_exposures',row.get('actual_source_row_exposures')),
   gradient_sum=row.get('attention_gradient_sum',row.get('source_gradient_sum')),
   full_trajectory_rebuilt=row.get('complete_trajectory_rebuilt',
    row.get('complete_FIT_tensors_and_events_rebuilt',False))))
 o=read(p/'OUTER_REVIEW.json');rep=read(p/'POLICY_REPLAY.json')
 assert all(w['static'][-1]['best']==w['learned'][-1]['best'] for w in rep['worlds'])
 review=dict(status='root_interpretation_complete_no_promotion',actual_unique_jobs=counts[name],
  new_curve_summaries=summaries,actual_outer_rows=o['rows'],frozen_winner=o['aggregates'],
  actual_paired=f.get('paired_comparisons',f.get('actual_self_disjoint_pairs')),
  actual_policy_replay=rep,interpretation=NOTES[name],
  all_saved_artifacts_audited=True,all_trajectories_rebuilt=name=='arithmetic_origin_v33',
  representative_full_rebuilds=9 if name!='arithmetic_origin_v33' else None,
  scientific_promotion=False,new_submission_created=False,development_folds_reused=True,
  original689_used=False,official_scores_used=False,noise_floor_calibrated=False)
 write(p/'ROOT_CURVE_INTERPRETATION.json',review)
 f.update(status='complete_root_interpreted_no_promotion',promotion_requires_root_interpretation=False,
  root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'))
 write(p/'FEEDBACK_REVIEW.json',f)
 reg['phases']=[z for z in reg['phases'] if z['phase']!=str(p)]
 reg['phases'].append(dict(phase=str(p),unique_RESULT_count=counts[name],failed=0,
  feedback_review_sha256=sha(p/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(p/'reviewed_jobs.json')))
 print(dict(phase=name,root_reviewed=counts[name],promoted=False))
reg['total_actual_unique_jobs']=sum(z['unique_RESULT_count'] for z in reg['phases'])
reg['total_actual_unique_jobs_reviewed']=reg['total_actual_unique_jobs']
write(ROOT/'PHASES_REVIEWED.json',reg)
print(dict(total_reviewed=reg['total_actual_unique_jobs_reviewed'],not_independent_algorithm_count=True))
