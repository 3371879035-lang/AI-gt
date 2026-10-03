"""Source-copied stage loader and baseline from audited B10 full19."""
import pathlib,json,hashlib,importlib.util,sys
import numpy as np,pandas as pd,torch
HERE=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11\line_parent_audit\full19')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def ih(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def module(n,p):
 if n in sys.modules:
  assert pathlib.Path(sys.modules[n].__file__).resolve()==pathlib.Path(p).resolve();return sys.modules[n]
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
class Baseline:
 def __init__(self,binding,names):self.binding=binding;self.names=names
 def predict(self,x):
  b=self.binding;root=pathlib.Path(b['source'])
  for n,h in b['source_sha256'].items():assert sha(root/n)==h
  models=pathlib.Path(b['canonical_models']);assert sha(models.parent/'FIT.json')==b['fit_metadata_sha256'];fm=json.loads((models.parent/'FIT.json').read_text());assert fm['identity']==b['identity'] and fm['fit_labels_only'] and not fm['fitted_full_data_model_loaded'];assert sha(models/'ARTIFACT_MANIFEST.json')==fm['models_manifest_sha256']
  rt=module('_full19_actual_baseline',root/'runtime.py');frame=pd.DataFrame(np.asarray(x),columns=self.names);frame.insert(0,'sample_id',np.arange(len(frame)));p,parts=rt.predict_frame(frame,models=models,return_parts=True)
  return p[:,0],.35*parts['actual_baseline_time']-b['shift']
def load_stage(config,x,query_x,names):
 tr=config['fit_idx'];va=config['query_idx'];assert len(tr)==len(x) and len(va)==len(query_x) and not set(tr)&set(va)
 bs=json.loads((HERE/'bindings.json').read_text());b=bs[ih(tr)];assert b['query_hash']==ih(va) and b['calibration_fit_hash']==ih(tr)
 checkpoints=[];sources=[];coefs=[]
 for e in b['entries']:
  assert sha(e['path'])==e['sha256'] and sha(e['source'])==e['source_sha256'];z=torch.load(e['path'],map_location='cpu',weights_only=True);raw=np.asarray(x)[:,[names.index(n) for n in z['recipe']['input_features']]]
  assert np.allclose(z['center'],raw.mean(0),rtol=1e-10,atol=1e-8) and np.allclose(z['scale'],np.where(raw.std(0)>1e-8,raw.std(0),1),rtol=1e-10,atol=1e-8)
  checkpoints.append(z);sources.append(pathlib.Path(e['source']).read_text('utf-8-sig'));coefs.append(e['coefficient'])
 assert len(checkpoints)==19 and abs(sum(coefs)-.65)<1e-12
 return b,checkpoints,sources,np.asarray(coefs)

