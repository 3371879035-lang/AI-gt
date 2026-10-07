from pathlib import Path
import json,hashlib,csv,datetime
import numpy as np
OUT=Path(r'D:\AI+钢铁\research\cross_project_diagnosis_20261004\steel2')
PROBE=OUT.parent/'gpu_concept_probe'
CLOUD=Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\cloud_steel_high_upside_20261001')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prefit=CLOUD/'table_episode_learner_20261002/reports/PREFIT_FREEZE.json'
target=next(s for s in json.loads(prefit.read_text(encoding='utf-8'))['scopes'] if s['name']=='repeat_f0_inner')
fr=CLOUD/'pressure_group_hierarchy_20261002/reports/FREEZE.json'
freeze=json.loads(fr.read_text(encoding='utf-8'));binding=freeze['cache_bindings']['repeat_f0_inner']
base=CLOUD/'frozen_repeat_20261001'
cp=base/'checkpoints/f0_inner';scope=json.loads((cp/'SCOPE.json').read_text(encoding='utf-8'))
rp=base/'reports/f0_inner.json';report=json.loads(rp.read_text(encoding='utf-8'))
pred=base/'artifacts/f0_inner_predictions.csv'
rows=list(csv.DictReader(pred.open(encoding='utf-8-sig')))
checks=[dict(path=str(cp/n),expected=h,actual=sha(cp/n),ok=sha(cp/n)==h) for n,h in binding['files'].items()]
fit=set(target['fit_ids']);q=set(target['query_ids']);cal=[]
for i,fold in enumerate(report['calibration_scope']):
    a=set(fold['fit_ids']); keys=list(fold)
    hold=next((k for k in ('query_ids','valid_ids','eval_ids') if k in fold),None)
    v=set(fold[hold]) if hold else set()
    cal.append(dict(fold=i,keys=keys,fit_rows=len(a),held_rows=len(v),fit_subset=a<=fit,query_absent=not bool(a&q),held_subset=v<=fit,fit_held_disjoint=not bool(a&v)))
cached={'status':'EXACT_ORDERED_FIT_AND_QUERY_FULL_V16_FOUND',
 'scope':'repeat_f0_inner','fit_rows':1468,'query_rows':368,
 'fit_ids_sha256':target['fit_ids_sha256'],'query_ids_sha256':target['query_ids_sha256'],
 'current_role_provenance':dict(path=str(prefit),sha256=sha(prefit)),
 'ordered_FIT_equal':scope['fit_ids']==target['fit_ids']==report['fit_ids'],
 'ordered_query_equal':[r['sample_id'] for r in rows]==target['query_ids']==report['query_ids'],
 'prediction':dict(path=str(pred),sha256=sha(pred),expected=binding['source_prediction_sha256'],verified=sha(pred)==binding['source_prediction_sha256'],columns=['source_iron','source_time'],meaning='FULL V16 predict_pipeline(bundle,Q)[V16], from frozen_repeat run.py:38; not standalone IMQ/PSpline, MAP or integrated alternatives'),
 'checkpoint_directory':str(cp),'checkpoint_files_checked':len(checks),'failed':[c for c in checks if not c['ok']],
 'report':dict(path=str(rp),sha256=sha(rp),expected=binding['source_report_sha256'],verified=sha(rp)==binding['source_report_sha256'],source_parity=report['source_parity'],all_pre_score_gates_passed=report['all_pre_score_gates_passed']),
 'calibration':cal,'fit_query_disjoint':not bool(fit&q),
 'source_paths':[dict(path=str(base/f),sha256=sha(base/f)) for f in ['run.py','model.py','source_recipe/v16_pipeline.py']],
 'new_model_loading':False,'new_replay_or_fit':False,'independent_scoring_performed':False}
wb=base/'cold/workspace_f0';mp=next(wb.glob('**/metadata.json'));m=json.loads(mp.read_text(encoding='utf-8'))
d=np.load(wb/'data/dataset.npz',allow_pickle=False);z=np.load(mp.with_name('predictions.npz'),allow_pickle=False)
wf=d['ids'][z['selection_train_idx']].tolist();wq=d['ids'][z['selection_valid_idx']].tolist()
cached['W07_rejected_scope_mismatch']={
 'path':str(mp.with_name('predictions.npz')),'sha256':sha(mp.with_name('predictions.npz')),
 'ordered_FIT_equal':wf==target['fit_ids'],'ordered_query_equal':wq==target['query_ids'],
 'FIT_overlap':len(set(wf)&fit),'query_overlap':len(set(wq)&q),
 'FIT_rows':len(wf),'query_rows':len(wq),'reason':'Same1468/368counts but different split; no matchingcontrol claim.'}
cached['C063_rejected_scope_mismatch']={'path':str(wb/'c063_results/repeat0/261001_30/predictions.npz'),'query_rows':918,'reason':'Outer scope, not repeat_f0_inner368. No matchedinner C063 prediction located.'}
(OUT/'SAME_FIT_FULL_V16_RECEIPT.json').write_text(json.dumps(cached,ensure_ascii=False,indent=2),encoding='utf-8')
review={
 'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'review_mode':'Independent read-only static reviewer plus read existing CPU engineering receipt; no new training/import/execution of prototype; caller packet/worker not yet audited',
 'source_hashes':{p.name:sha(p) for p in (PROBE/'source').glob('*.py')},
 'engineering_receipt':{'path':str(PROBE/'ENGINEERING_CPU.json'),'sha256':sha(PROBE/'ENGINEERING_CPU.json'),'scope':'syntheticCPU only; source arithmetic ~1e-12 and fullstate2to3 tests reported; no GPU or official science result'},
 'disposition':'STATIC_MODEL_REVIEW_CONDITIONALLY_ACCEPTABLE_FOR_BOUNDED_MECHANISM_PROBE; NOT_FULL_STRONG_PARENT_RESTORATION_OR_LIVE_ADMISSION',
 'findings':[
  {'severity':'information','topic':'baseline','finding':'step0 reconstructs sum of 14 IMQ latentIron block contributions plus13Time PSpline blocks, including standardization intercept correction. Iron uses latentIron+.35*Time. Correct standalone initialization, NOT fullV16/W07/C063. Actualpacket baseline equality and no clamp activation still required.'},
  {'severity':'information','topic':'labelboundary','finding':'Geometry.fit takes onlyFITx/y/ids; transform/native_predict onlyqueryfeatures. Engine stores onlyFITtargets. AllFIT supervised concepts are not rowexcluded teacher; this is valid supervised FIT representation, not end-to-end honesty claim.'},
  {'severity':'information','topic':'mechanism','finding':'P physicalnormalizedMAE; C adds ||d g/d h-theta||²; J adds ||dg/dh||², coefficient1. g are latentlogIron/logTime; h are standardized supervised concepts, not rawphysicalinput derivatives. Category is discrete, not differentiated. Theta subtraction retains gradients. Sameinit/rows but secondorder backprop compute differs.'},
  {'severity':'required_before_admission','topic':'packetidentity','finding':'ConceptEngine accepts any nonempty scope_binding by design. Worker must independently enforce frozen source and packet hashes, orderedFIT/queryIDs, disjointroles, rawfeature official identity, category mapping, absencequerytruth and no serialized global2754labels.'},
  {'severity':'required_before_admission','topic':'GPUresume','finding':'CPU receipt does not establish CUDA exactrestore. Before science, sameGPU2to3 freshprocess restoresmodel/Adam/allRNG/rowgenerator and compare fullstate; CUBLAS_WORKSPACE_CONFIG set beforeCUDAinit. No CPU_GPU bitexact claim.'},
  {'severity':'required_before_scoring','topic':'strongcontrol','finding':'Use exactsameFIT FULL V16 source columns located in SAME_FIT_FULL_V16_RECEIPT.json. W07 nestedcache has same rowcounts but actualdifferentIDs and must be rejected. C063 outer918 is invalidinnercontrol. Retain P/C/J 0/500 unchanged and gate allartifacts before localquerymetric; no metric-driven knob changes.'},
  {'severity':'limitation','topic':'scope','finding':'500updates is bounded diagnostic exposure, not enough evidence to conclude entire architecture converged/failed. Only owninner feedback may allocate later admissible depth; no claim newofficialgain.'}
 ],
 'strong_control_receipt':str(OUT/'SAME_FIT_FULL_V16_RECEIPT.json')}
(OUT/'INDEPENDENT_GPU_PROTOTYPE_REVIEW.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'fullV16_orderedFIT':cached['ordered_FIT_equal'],'fullV16_orderedquery':cached['ordered_query_equal'],'checkpoints_checked':len(checks),'failed':len(cached['failed']),'calibration':cal,'review_path':str(OUT/'INDEPENDENT_GPU_PROTOTYPE_REVIEW.json')},ensure_ascii=False))
