"""Model-only T2 inference. No cached test predictions or sample-ID lookup."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys, importlib.util, json, hashlib
import numpy as np, pandas as pd
import torch
from torch import nn
import joblib

ROOT=Path(__file__).resolve().parent
FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
SEEDS=[260927,260928,260931,260932,260933,260934]
torch.set_num_threads(1)

def load_sources():
    sys.path.insert(0,str(ROOT/'source/work/v20y_final_20260926'))
    sys.path.insert(0,str(ROOT/'source/work/massdream_rrsi_v2_20260926'))
    import core, additive, v16_pipeline, v17_pipeline, v20y_model, learners
    s=importlib.util.spec_from_file_location('t2_product',ROOT/'source/product/distribution.py')
    dist=importlib.util.module_from_spec(s);s.loader.exec_module(dist)
    return v20y_model,learners,dist

def read_frame(data,kind):
    data=Path(data);a=pd.read_csv(data/(kind+'_samples.csv'));b=pd.read_csv(data/(kind+'_features.csv'))
    if not a.sample_id.is_unique or not b.sample_id.is_unique or set(a.sample_id)!=set(b.sample_id):raise ValueError('Sample/feature ID mismatch')
    frame=a.merge(b,on='sample_id',sort=False,validate='one_to_one')
    if frame.sample_id.tolist()!=a.sample_id.tolist():raise ValueError('Output order changed')
    if not np.isfinite(frame[FEATURES].to_numpy(float)).all():raise ValueError('Nonfinite features')
    if kind=='test' and any(n in a.columns or n in b.columns for n in ['tap_iron','tap_time_len']):raise ValueError('Test target fields forbidden')
    return frame

class ResidualBlock(nn.Module):
    def __init__(self,width):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
    def forward(self,h):return h+self.net(h)/np.sqrt(2)

class ResidualNet(nn.Module):
    def __init__(self,input_dim,width,depth):
        super().__init__();self.input=nn.Linear(input_dim,width);self.blocks=nn.Sequential(*[ResidualBlock(width) for _ in range(depth+1)])
        self.head=nn.Linear(width,2);self.skip=nn.Linear(input_dim,2,bias=False)
    def forward(self,a):return self.head(self.blocks(torch.nn.functional.gelu(self.input(a))))+self.skip(a)

def expert_predict(checkpoint,x,dist):
    z=torch.load(checkpoint,map_location='cpu',weights_only=True);p=dist.validate_recipe(z['recipe'])
    columns=p['input_features'];cols=z['cols'];dummy=np.ones((2,2))
    model=dist._model(len(columns),dummy,cols,p,z['seed']);model.load_state_dict(z['state_dict']);model.eval()
    arr=x[columns].to_numpy(float);arr=(arr-np.array(z['center']))/np.array(z['scale'])
    with torch.no_grad():pred=np.concatenate([model(torch.tensor(arr[i:i+p['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(arr),p['batch_size'])])
    return pred[:,0]

def seal_models(models):
    models=Path(models)
    paths=[models/'v20y.joblib',models/'mdv2_preprocessing_teacher.joblib',models/'mdv2_net.pt',models/'mdv2_bounds.json',models/'upstream_expert_260927.pt']+[models/f'expert_{s}.pt' for s in SEEDS]
    report={'models':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'sources':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'source').rglob('*') if p.is_file() and p.suffix in ['.py','.json']}}
    (models/'ARTIFACT_MANIFEST.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report

def verify_models(models):
    p=models/'ARTIFACT_MANIFEST.json'
    if not p.exists():raise ValueError('Missing model/source integrity manifest')
    report=json.loads(p.read_text('utf-8'))
    for name,expected in report['models'].items():
        if hashlib.sha256((models/name).read_bytes()).hexdigest()!=expected:raise ValueError('Model hash mismatch: '+name)
    for name,expected in report['sources'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError('Source hash mismatch: '+name)

def predict_frame(frame,models=None,return_parts=False):
    models=Path(models or ROOT/'models');verify_models(models);_,learners,dist=load_sources()
    if any(k in frame.columns for k in ['tap_iron','tap_time_len']):raise ValueError('Prediction input includes target')
    base=joblib.load(models/'v20y.joblib').predict(frame)
    learners._history_components()
    rep,tf,joint,time=joblib.load(models/'mdv2_preprocessing_teacher.joblib')
    raw=frame[FEATURES].to_numpy(float);jf=joint.predict(frame);lt=time.predict_log(frame)
    teacher=np.exp(np.column_stack([jf[:,0]-.35*jf[:,1]+.35*lt,lt]))
    teacher_z=tf.encode(teacher);arr=np.column_stack([rep.transform(raw),teacher_z])
    state=torch.load(models/'mdv2_net.pt',map_location='cpu',weights_only=True)
    model=ResidualNet(state['input_dim'],state['width'],state['depth']);model.load_state_dict(state['state_dict']);model.eval()
    with torch.no_grad():z=np.concatenate([model(torch.tensor(arr[i:i+256],dtype=torch.float32)).numpy() for i in range(0,len(arr),256)])+teacher_z
    residual=tf.decode(z);bounds=json.loads((models/'mdv2_bounds.json').read_text('utf-8'))
    residual=np.clip(residual,np.array(bounds['lower']),np.array(bounds['upper']))
    mdv2_time=.75*base[:,1]+.25*residual[:,1]
    members=np.array([expert_predict(models/f'expert_{s}.pt',frame,dist) for s in SEEDS],dtype=np.float64)
    upstream_first=expert_predict(models/'upstream_expert_260927.pt',frame,dist).astype(np.float64)
    # Preserve the original ProductAugmented export and the subsequent baseline
    # recovery. Round intermediate export to its documented CSV precision only;
    # no sample-specific correction or result cache is consulted.
    original_product=.5*mdv2_time+.25*upstream_first+.25*members[1]
    original_product=np.array([float(f'{v:.10f}') for v in original_product])
    actual_baseline=2*original_product-.5*(members[0]+members[1])
    result=np.c_[base[:,0],.5*actual_baseline+.5*members.mean(0)]
    if not np.isfinite(result).all() or (result<=0).any():raise ValueError('Invalid predictions')
    return (result,{'v20y':base,'mdv2_raw':residual,'mdv2_time':mdv2_time,'actual_baseline_time':actual_baseline,'original_product_time':original_product,'expert_times':members}) if return_parts else result

def write_result(path,ids,pred):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid,(iron,time) in zip(ids,pred):f.write(f'{sid},{iron:.10f},{time:.10f}\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()
