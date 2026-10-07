"""Independent numerical and provenance checks; does not trust the runner's exit code."""
from pathlib import Path
import csv, hashlib, json, math, time, zipfile
import numpy as np
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'paths.json').read_text(encoding='utf-8-sig'))
PKG=Path(P['package']); FULL=ROOT/'full_work'; MODELS=PKG/'AIC-2026-53177580-模型文件'
REF=PKG/'AIC-2026-53177580-结果文档'/'result.csv'
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    rows=list(csv.reader(Path(path).open(encoding='utf-8-sig',newline='')))
    return rows[0],rows[1:]
def array(path):
    h,r=read(path);return np.array([[float(v) for v in row[1:]] for row in r])
status=json.loads((ROOT/'evidence'/'runtime_status.json').read_text(encoding='utf-8'))
assert len(status['runs'])==2 and all(r['returncode']==0 and r['initially_absent'] for r in status['runs'])
full_start=status['runs'][1]['started']
header,rows=read(FULL/'result.csv')
_,test=read(ROOT/'data'/'test_samples.csv')
ids=[r[0] for r in test]
reference_ids=json.loads((MODELS/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))
iron_ref=np.array([float(v) for v in (MODELS/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
e235_ref=array(MODELS/'time'/'e235_time_package_result.csv')[:,1]
e235_csv=FULL/'e235'/'result.csv'; cold_csv=FULL/'cold_iron'/'result.csv'
e235_new=array(e235_csv)[:,1];iron_new=array(cold_csv)[:,0]
keys=json.loads((MODELS/'time'/'expert_keys.json').read_text(encoding='utf-8'))
pred_files=[FULL/'experts'/('%s_%s_%s.npy'%tuple(k)) for k in keys]
pred_files += [FULL/'experts'/('poolT_base_%d.npy'%s) for s in range(500001,500041)]
pred=np.vstack([np.load(f,allow_pickle=False) for f in pred_files])
with np.load(MODELS/'time'/'experts_full_time.npz',allow_pickle=False) as z:
    pref=np.vstack([z['pool'],np.stack([np.load(MODELS/'time'/'poolT'/('t_%d.npy'%s)) for s in range(500001,500041)])])
pool=np.median(pred,axis=0);pool-=pool.mean()-e235_new.mean()
time_new=.70*e235_new+.30*pool;time_new-=time_new.mean()-126.24783052173914
assembled='sample_id,pred_tap_iron,pred_tap_time_len\n'+''.join('%s,%.10f,%.10f\n'%(sid,ir,tv) for sid,ir,tv in zip(ids,iron_new,time_new))
(ROOT/'independent_assembled.csv').write_text(assembled,encoding='utf-8',newline='')
rep=json.loads((FULL/'experts'/'RETRAIN_REPORT.json').read_text(encoding='utf-8'))
kit=FULL/'e235_train'/'research'/'user_requested_E235'/'MODEL_REPRODUCTION'
refit=json.loads((kit/'evidence'/'FULL_REFIT.json').read_text(encoding='utf-8'))
freeze=json.loads((kit/'DEPLOYMENT_FREEZE.json').read_text(encoding='utf-8'))
artifact_manifest=json.loads((kit/'E235_ARTIFACT_MANIFEST.json').read_text(encoding='utf-8'))
manifest_mismatch=[name for name,h in artifact_manifest.items() if digest(kit/name)!=h]
new_model=kit/'e235_model.joblib'
frozen_csv=ROOT/'frozen_work'/'result.csv'
finalsha=digest(FULL/'result.csv');refsha=digest(REF)
gates={
 'header_exact':header==['sample_id','pred_tap_iron','pred_tap_time_len'],
 'rows_322':len(rows)==322,
 'ids_unique':len(set(r[0] for r in rows))==322,
 'ids_match_raw_and_package':[r[0] for r in rows]==ids==[str(x) for x in reference_ids],
 'finite_positive':all(math.isfinite(float(x)) and float(x)>0 for row in rows for x in row[1:]),
 '181_experts_actual_outputs':len(pred_files)==181 and len(set(pred_files))==181 and pred.shape==(181,322),
 '181_exact':np.array_equal(pred,pref),
 'expert_report_complete':rep['total']==181 and rep['finished']==181 and rep['identical']==181 and rep['all_identical'],
 'expert_outputs_new':all(f.stat().st_mtime>=full_start for f in pred_files),
 'new_e235_model':new_model.stat().st_mtime>=full_start,
 'e235_refit_11_epochs':freeze['settings']['epochs']==11 and [row['epoch'] for row in refit['curves']]==list(range(12)),
 'e235_model_manifest_exact':not manifest_mismatch,
 'e235_predictions_exact':np.array_equal(e235_new,e235_ref),
 'iron_predictions_exact':np.array_equal(iron_new,iron_ref),
 'full_csv_exact_reference':(FULL/'result.csv').read_bytes()==REF.read_bytes(),
 'frozen_csv_exact_reference':frozen_csv.read_bytes()==REF.read_bytes(),
 'independent_assembly_exact':assembled.encode('utf-8')==(FULL/'result.csv').read_bytes(),
 'raw_data_unchanged':all(digest(ROOT/'data'/name)==entry['sha256'] for name,entry in P['data_hashes'].items()),
 'frozen_archive_unchanged':digest(P['frozen_source_zip'])==P['source_zip_sha256'],
}
source_base=Path(P['source_zip']).parent
before=json.loads((ROOT/'evidence'/'source_before.json').read_text(encoding='utf-8-sig'))
after={f.relative_to(source_base).as_posix():{'sha256':digest(f),'size':f.stat().st_size} for f in source_base.rglob('*') if f.is_file()}
changed=[k for k,v in before.items() if after.get(k)!=v]
added=[k for k in after if k not in before]
gates['candidate_zip_unchanged']=not changed and not added
orig=Path(P['original_package'])
original_now={f.relative_to(orig).as_posix():{'sha256':digest(f),'size':f.stat().st_size} for f in orig.rglob('*') if f.is_file()}
original_before=json.loads((ROOT/'evidence'/'pre_slim_state.json').read_text(encoding='utf-8'))['original_files']
gates['original_source_zip_unchanged']=digest(P['original_zip'])==P['original_sha256']
gates['original_source_folder_unchanged']=original_now==original_before
isolation=ROOT/'evidence'/'isolation_events.jsonl'
events=[json.loads(line) for line in isolation.read_text(encoding='utf-8').splitlines()] if isolation.exists() else []
denied=[e for e in events if e['event'].startswith('denied')]
gates['no_old_workspace_or_network_dependency']=not denied
summary={'source_zip_sha256':P['source_zip_sha256'],'gates':gates,'passed':all(gates.values()),
 'full_csv_sha256':finalsha,'reference_csv_sha256':refsha,'independent_assembly_sha256':digest(ROOT/'independent_assembled.csv'),
 'iron_max_abs_delta':float(np.abs(iron_new-iron_ref).max()),'e235_max_abs_delta':float(np.abs(e235_new-e235_ref).max()),
 '181_max_abs_delta':float(np.abs(pred-pref).max()),'expert_report':{k:v for k,v in rep.items() if k!='rows'},
 'new_e235_model_sha256':digest(new_model),'e235_training_rows':refit['training_rows'], 'e235_curves':refit['curves'],
 'manifest_mismatch':manifest_mismatch,'original_changed':changed,'original_added':added,
 'isolation_event_counts':{k:sum(e['event']==k for e in events) for k in set(e['event'] for e in events)},
 'boundary':'E235 warm-refit uses delivered own-trained initializers. No claim that every ancestor was retrained from random initialization. Hidden official labels/score unavailable.',
 'runtime':status,'verified_at':time.time()}
(ROOT/'evidence'/'independent_verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:summary[k] for k in ['passed','gates','full_csv_sha256','iron_max_abs_delta','e235_max_abs_delta','181_max_abs_delta']},ensure_ascii=False,indent=2))
raise SystemExit(0 if summary['passed'] else 1)
