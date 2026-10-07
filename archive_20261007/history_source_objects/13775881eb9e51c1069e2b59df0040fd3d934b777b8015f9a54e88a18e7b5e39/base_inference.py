"""Generate five submission CSVs solely from features and learned parameters."""
from pathlib import Path
import os,sys,json,hashlib,importlib.util,zipfile
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def predict_member(path,frame):
    z=torch.load(path,map_location='cpu',weights_only=True)
    if sha(ROOT/'source'/z['module'])!=z['source_sha256']:raise ValueError('Source hash mismatch')
    sys.path.insert(0,str(ROOT/'source'));d=__import__(Path(z['module']).stem)
    p=d.validate_recipe(z['recipe']);model=d._model(len(p['input_features']),np.ones((2,2)),z['cols'],p,z['seed'])
    model.load_state_dict(z['state_dict']);model.eval()
    a=(frame[p['input_features']].to_numpy(float)-np.asarray(z['center']))/np.asarray(z['scale'])
    with torch.no_grad():out=np.concatenate([model(torch.tensor(a[i:i+p['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(a),p['batch_size'])])
    return out[:,0,1] if out.ndim==3 else out[:,0]
def main():
    from run_requested_e235 import main as run_current
    run_current()

if __name__ == "__main__":
    main()
