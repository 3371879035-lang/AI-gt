import pathlib,json,sys,subprocess,numpy as np,hashlib
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import paired_decoder as p
report=[]
for fold in ['dev0','dev1']:
 for arm in ['frozen','in_fit','oof']:
  key='smoke_'+fold+'_'+arm;r=json.loads((O/'results'/(key+'.json')).read_text());a=O/'artifacts'/key;out=a/'cold.npy';subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(O/'cold_predict.py'),str(a/'model.pt'),fold,str(out)],check=True)
  with np.load(a/'predictions.npz') as z:expected=z['pred'];parent=z['parent']
  cold=np.load(out);assert np.array_equal(expected,cold);c=json.loads((a/'curves.json').read_text())
  assert c['selected_settings']['epochs'] in [0,1,2]
  for stage in ['selection','refit']:
   assert c[stage][0]['epoch']==0
   for row in c[stage][1:]:
    u=row['update'];assert u and u['raw_fit_after']<=u['raw_fit_before']+1e-13
  if arm=='frozen':assert abs(cold-parent).max()<1e-8
  report.append(dict(fold=fold,arm=arm,cold_bitwise_equal=True,epochs=r['selected_settings']['epochs'],bounded_local_delta_only=r['score_delta_vs_same_local_parent'],curves=c,source_hash=r['source_hash']))
with np.load(O/'data/dataset.npz') as z:X=z['X'];names=z['names'].tolist()
a=json.loads((O/'data/warm_experts/dev0/manifest.json').read_text())['selection'];negative=[]
for label,fit,query in [('overlap',a['fit_idx'],a['query_idx'][:-1]+[a['fit_idx'][0]]),('fit_order',a['fit_idx'][::-1],a['query_idx']),('query_order',a['fit_idx'],a['query_idx'][::-1])]:
 try:p.load_stage(dict(fit_idx=fit,query_idx=query),X[fit],X[query],names)
 except (AssertionError,KeyError):negative.append(label)
 else:raise AssertionError('Bad row scope accepted')
H=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20');files=[H/'expert_target_pc.py',H/'unrolled_target_pc.py',H/'functional_mixture_lad.py',H/'capacity_matched_features.py',H/'snapshots/60554d454d3ea7a68313/functional_mixture_lad.py',H/'snapshots/7a4c2745fd6b6fc93a5d/expert_target_pc.py',H/'snapshots/7a4c2745fd6b6fc93a5d/unrolled_target_pc.py']
r=dict(status='PAIRED_CAUSAL_ENGINEERING_PASS_NOT_FROZEN_OR_FORMALLY_QUEUED',smokes=report,negative_scope_tests=negative,history_source_hashes=[dict(path=str(f),sha256=p.sha(f)) for f in files],history_conflict='C059/060/061 and C086 encode20 contrasts and predict parent*(1+scalar target coordinate), with attention/PC or amortized head. C078/079/080 and C084/085 solve physical linear function-mixture coefficients, optionally nominal groups. These previously used actual19 OOF labels. Current graph changes each semantic log member by an input-conditioned linear shift, then sums19 exponentials with fixed original .65 coefficients plus actual .35 baseline. It is neither historical scalar residual decoding nor convex/signed linear member pooling.',causal_proposal='Same41-dimensional raw22 plus19 semantic-log design and798 trainable parameters, common fit-only scaler from raw and honest logs, zero shifts, same covariance and actual risk acceptance; vary in-fit vs row-excluding OOF log branches/fixed baseline during supervised fit. Both serve the same full-current-fit arbitrary-X graph. Teacher self-inclusion and training size jointly change; causal inference is this joint supervision boundary only.',source_hashes={f.name:p.sha(f) for f in O.glob('*.py')},component_hashes=json.loads((O/'component_hashes.json').read_text()),limitations=['Max2 bounded smoke, no generalization gain claim.','Raw22 design includes numeric spout as supplied; no separate nominal preprocessing in this particular fixed design.','OOF components are verified cached fit-bound replay arrays, never outer query targets; source/hash provenance is in parent honest-information diagnostic.','Fit-only calibrated shift reused; not recomputed.','Historical actual19 OOF coverage retained; no claim of new OOF gating generally.'])
(O/'PAIRED_CAUSAL_ENGINEERING_REPORT.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps({'status':r['status'],'smokes':[{k:v[k] for k in ['fold','arm','epochs','bounded_local_delta_only']} for v in report]}))
