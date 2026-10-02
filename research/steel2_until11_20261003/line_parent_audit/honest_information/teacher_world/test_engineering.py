import pathlib,json,sys,numpy as np,subprocess,copy
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import world_decoder as w
summary=[]
for fold in ['dev0','dev1']:
 for arm in ['frozen_world','learned_world']:
  key='bounded_'+fold+'_'+arm;a=O/'artifacts'/key;r=json.loads((O/'results'/(key+'.json')).read_text());out=a/'cold.npy';subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(O/'cold_predict.py'),str(a/'model.pt'),fold,str(out)],check=True)
  with np.load(a/'predictions.npz') as z:expected=z['pred']
  assert np.array_equal(expected,np.load(out));c=json.loads((a/'curves.json').read_text());assert c['selection'][0]['epoch']==0
  for stage in ['selection','refit']:
   for row in c[stage][1:]:
    u=row['update'];assert u and u['raw_fit_after']<=u['raw_fit_before']+1e-13
  summary.append(dict(fold=fold,arm=arm,selected_epochs=r['selected_settings']['epochs'],wmape_time=r['metrics']['wmape_time'],score=r['metrics']['score'],delta_vs_actual_full_W07=r['score_delta_vs_same_local_parent'],cold_bitwise_equal=True,curves=c))
for fold in ['dev0','dev1']:
 frozen=next(v for v in summary if v['fold']==fold and v['arm']=='frozen_world');learn=next(v for v in summary if v['fold']==fold and v['arm']=='learned_world');learn['delta_vs_frozen_world_control']=learn['score']-frozen['score']
# Test runtime source and semantic recipe/seed binding through in-memory faults; no asset modified.
model=w.World.load(O/'artifacts/bounded_dev0_frozen_world/model.pt');b=model.binding;worlds=json.loads((O/'world_bindings.json').read_text());original_load=w.json.loads;negative=[]
def check_modified(label,mutation):
 malformed=copy.deepcopy(worlds);mutation(malformed[b['fit_hash']][0])
 def replacement(raw,*args,**kwargs):
  parsed=original_load(raw,*args,**kwargs)
  return malformed if isinstance(parsed,dict) and b['fit_hash'] in parsed and isinstance(parsed[b['fit_hash']],list) else parsed
 w.json.loads=replacement
 try:w.world_models(b,model.names,model.coefficients,model.center,model.scale)
 except (AssertionError,KeyError):negative.append(label)
 else:raise AssertionError('Bad teacher binding accepted '+label)
 finally:w.json.loads=original_load
check_modified('teacher_contains_query',lambda t:t['teacher_fit_idx'].append(b['_current_query'][0]))
check_modified('duplicate_teacher_hold_coverage',lambda t:t['teacher_hold_idx'].append(t['teacher_hold_idx'][0]))
check_modified('source_hash',lambda t:t['entries'][0].update(source_sha256='0'*64))
check_modified('checkpoint_hash',lambda t:t['entries'][0].update(sha256='0'*64))
check_modified('seed',lambda t:t['entries'][0]['member'].update(seed=-1))
check_modified('recipe',lambda t:t['entries'][6]['member'].update(rebuilt_job='pool_d3_260931'))
H=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20');P=H.parent/'20261002_until22';history=[]
for p in (H/'results').glob('S2_C08[456]*.json'):a=json.loads(p.read_text());history.append(dict(path=str(p),sha256=w.sha(p),status=a['status'],experiment=a['experiment_id'],selected_epochs=a['selected_epochs']))
for p in (P/'results').glob('E397_AlignedDisjointTeacherCommittee*.json'):a=json.loads(p.read_text());history.append(dict(path=str(p),sha256=w.sha(p),status=a['status'],experiment=a['experiment_id'],selected_epochs=a['selected_settings']['epochs'],same_teacher_graph=True))
files=[H/'capacity_matched_features.py',H/'functional_mixture_lad.py',H/'unrolled_target_pc.py',P/'aligned_crossfit_committee.py',P/'crossfit_disagreement_routing.py']
r=dict(status='TEACHER_WORLD_ENGINEERING_COMPLETE_PENDING_ROOT_REVIEW_NOT_FROZEN',smokes=summary,negative_binding_tests=negative,queryX_diagnostic=json.loads((O/'QUERY_X_FUNCTION_DIAGNOSTIC.json').read_text()),history_completed=history,history_source_hashes=[dict(path=str(p),sha256=w.sha(p)) for p in files],actual_graph_difference='Old capacity_matched_features averages20 contrast query inputs; its LAD/PC decoder retains fullparent origin. Old aligned13 committee predicts fullparent + mean scalar gate disagreements and epoch0 is fullparent, with separate gate/world. Here one shared798parameter input-conditioned branch-logshift recomposes19 exponentials independently inside each actual complete19 world then averages physical predictions; epoch0 is actual teacher committee. Thus service matching idea is historical, but exact new nonlinear graph is not merely 13->19 or renamed.',causal_scope='Intervene only shared branch learner serving world distribution; OOF training features, original coefficients, raw/log design, covariance/raw-risk acceptance fixed as prior paired arm. This matches teacher training size but OOF singleworld vs serving3-world averaging still differs; no pure causal proof. Iron comes from actual full-fit canonical model to keep comparison Time-only.',source_hashes={p.name:w.sha(p) for p in O.glob('*.py')},world_bindings_sha256=w.sha(O/'world_bindings.json'),limitations=['Max2 bounded smoke, max20 supported fixed budget; no step/penalty/seed sweep.','Report distinguishes delta vs frozen weaker committee and vs actual fullW07.','Fit-only calibrated trace constants reused, not recalculated.','No outer query targets supplied to model fit; worker uses them only for final evaluation.','All new assets inside teacher_world; old B11 source unchanged.','Raw22 numericspout design kept identical to paired boundary; no hidden neuron alignment.'])
(O/'TEACHER_WORLD_ENGINEERING_REPORT.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps({'status':r['status'],'smokes':[{k:v[k] for k in ['fold','arm','selected_epochs','delta_vs_actual_full_W07']} for v in summary],'negative_tests':negative}))
