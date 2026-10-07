"""Fresh-process source-bound serving replay; labels never accessed."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,importlib.util
import psutil
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
key=sys.argv[1]
allowed={f'DREAM_P4_{arm}_dev{fold}' for arm in ('Endpoint','Midpoint') for fold in (0,1)}
if key not in allowed:raise ValueError('Unreviewed cold-replay job')
if psutil.virtual_memory().available/2**30<5.9:raise MemoryError('Fresh replay reserve')
import numpy as np
j=json.loads((ROOT/'jobs'/(key+'.json')).read_text('utf-8'))
r=json.loads((ROOT/'results'/(key+'.json')).read_text('utf-8'))
source=Path(j['source_directory']).resolve()
assert source.is_relative_to(ROOT/'snapshots') and r['status']=='completed'
assert sha(r['model_path'])==r['model_sha256'] and sha(ROOT/'data/dataset.npz')==j['dataset_sha256']
for name,digest in j['source_files'].items():assert sha(source/name)==digest
sys.path.insert(0,str(source))
spec=importlib.util.spec_from_file_location('_fresh_P4_model',source/j['module'])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.torch.set_num_threads(1)
path=ROOT/'artifacts'/key/'predictions.npz'
assert sha(path)==r['prediction_sha256']
with np.load(path,allow_pickle=False) as z:idx=z['valid_idx'];parent=z['parent'];expected=z['pred']
with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'][idx].astype(float)
actual=m.Model.load(r['model_path']).predict(x,parent)
assert np.array_equal(actual,expected) and np.array_equal(actual[:,0],parent[:,0])
record=dict(status='PASS',job=key,source_hash=j['source_hash'],model_sha256=r['model_sha256'],
    prediction_file_sha256=r['prediction_sha256'],replay_source_sha256=sha(__file__),
    fresh_process_bitwise=True,Iron_bitwise_matched_parent=True,labels_accessed=False,
    rss_gib=psutil.Process().memory_info().rss/2**30,available_gib=psutil.virtual_memory().available/2**30)
if record['available_gib']<5:raise MemoryError('Fresh replay exhausted reserve')
(ROOT/'artifacts'/key/'FRESH_COLD_REPLAY.json').write_text(json.dumps(record,indent=2)+'\n','utf-8')
print(json.dumps(record))
