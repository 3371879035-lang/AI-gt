"""Independent auditor: verify fresh arrays and label the scope honestly."""
from pathlib import Path
import csv, hashlib, importlib.metadata, json, platform, sys, zipfile
import numpy as np
A=Path(__file__).resolve().parent
P=json.loads((A/'paths.json').read_text('utf-8'))
PKG=Path(P['package']); REF=PKG/'AIC-2026-53177580-结果文档/result.csv'
M=PKG/'AIC-2026-53177580-模型文件'; TIME=M/'time'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f);header=next(reader);body=list(reader)
    return header,body
refh,refr=rows(REF); irh,irr=rows(A/'iron_cold_output/result.csv')
fh,fr=rows(A/'frozen_inference/result.csv');eh,er=rows(A/'frozen_inference/e235/result.csv')
report=json.loads((A/'experts_cold/RETRAIN_REPORT.json').read_text('utf-8'))
assert report['total']==report['finished']==report['identical']==181 and report['all_identical']
keys=json.loads((TIME/'expert_keys.json').read_text('utf-8'))
p141=np.vstack([np.load(A/'experts_cold'/f'{f}_{v}_{s}.npy') for f,v,s in keys])
p40=np.vstack([np.load(A/'experts_cold'/f'poolT_base_{s}.npy') for s in range(500001,500041)])
with np.load(TIME/'experts_full_time.npz') as z:assert np.array_equal(p141,z['pool'])
assert all(np.array_equal(p40[i],np.load(TIME/'poolT'/f't_{s}.npy')) for i,s in enumerate(range(500001,500041)))
ids=[r[0] for r in refr]
assert ids==[r[0] for r in irr]==[r[0] for r in fr]==[r[0] for r in er]
with (A/'data/test_samples.csv').open(encoding='utf-8-sig',newline='') as f:official_ids=[r['sample_id'] for r in csv.DictReader(f)]
assert ids==official_ids and len(ids)==len(set(ids))==322
iron=np.array([float(r[1]) for r in irr]); ironref=np.array([float(r[1]) for r in refr])
e235=np.array([float(r[2]) for r in er]);eref=np.array([float(r[2]) for r in rows(TIME/'e235_time_package_result.csv')[1]])
assert np.array_equal(iron,ironref) and np.array_equal(e235,eref)
median=np.median(np.vstack([p141,p40]),axis=0); median-=median.mean()-e235.mean()
time=.70*e235+.30*median; time-=time.mean()-126.24783052173914
payload='sample_id,pred_tap_iron,pred_tap_time_len\n'+''.join(f'{sid},{r[1]},{t:.10f}\n' for sid,r,t in zip(ids,irr,time))
out=A/'mixed_reconstruction';out.mkdir(exist_ok=False)
(out/'result.csv').write_text(payload,encoding='utf-8',newline='')
assert (out/'result.csv').read_bytes()==REF.read_bytes()==(A/'frozen_inference/result.csv').read_bytes()
with zipfile.ZipFile(out/'submission.zip','w',zipfile.ZIP_DEFLATED) as z:
    info=zipfile.ZipInfo('result.csv',(2026,10,7,12,0,0));info.compress_type=zipfile.ZIP_DEFLATED
    z.writestr(info,payload.encode('utf-8'))
with zipfile.ZipFile(out/'submission.zip') as z:assert z.namelist()==['result.csv'] and z.testzip() is None and z.read('result.csv')==REF.read_bytes()
old=json.loads((A/'evidence/source_before.json').read_text('utf-8'))
data_after={n:{'sha256':sha(A/'data'/n),'bytes':(A/'data'/n).stat().st_size} for n in P['data_hashes']}
assert data_after==P['data_hashes']
base=Path(P['source_zip']).parent
new={f.relative_to(base).as_posix():{'sha256':sha(f),'size':f.stat().st_size} for f in base.rglob('*') if f.is_file()}
diff=[k for k in sorted(set(old)|set(new)) if old.get(k)!=new.get(k)]
(A/'evidence/source_after.json').write_text(json.dumps(new,ensure_ascii=False,indent=2),'utf-8')
eexec=json.loads((A/'evidence/e235_cold_prepared_execution.json').read_text('utf-8'))
result={'verdict':'PARTIAL_REPRODUCTION_E235_TRAIN_BLOCKED','source_zip_sha256':P['source_zip_sha256'],
 'environment':{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'versions':{n:importlib.metadata.version(n) for n in ['numpy','scipy','pandas','scikit-learn','catboost','joblib','torch','pytest','threadpoolctl']}},
 'source_unchanged':not diff,'source_changed_files':diff,'copied_raw_data_unchanged':True,'data_hashes_after':data_after,'rows':322,'official_id_order':True,'finite_positive':bool(np.isfinite(np.c_[iron,time]).all() and (np.c_[iron,time]>0).all()),
 'iron_cold_train':True,'iron_max_abs_diff':float(abs(iron-ironref).max()),'experts_cold':{k:report[k] for k in ['total','finished','identical','all_identical','max_abs_diff_overall','seconds_total']},
 'e235_frozen_weight_inference':True,'e235_max_abs_diff':float(abs(e235-eref).max()),'e235_training_ok':eexec['ok'],
 'e235_training_failure':'Blocked external old research directory at freeze; no new E235 training completed.',
 'frozen_inference_csv_sha256':sha(A/'frozen_inference/result.csv'),'mixed_reconstruction_csv_sha256':sha(out/'result.csv'),'reference_csv_sha256':sha(REF),
 'mixed_reconstruction_scope':'Fresh Iron + fresh 181 Time experts + inference from supplied trained E235 weights. NOT full-chain scratch training.',
 'zip_payload_identical':True,'submission_zip_sha256':sha(out/'submission.zip'),'official_score_independently_verified':False}
(A/'evidence/ACTUAL_REPRODUCTION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
