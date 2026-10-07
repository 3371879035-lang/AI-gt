"""One latest fixed12 fullfit, then independent fresh cold. ROOT gate required."""
from pathlib import Path
import os,sys,json,hashlib,importlib.util,time,zipfile
P=Path(__file__).resolve().parent
R=P.parents[1]
KIT=Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION")
SCI=P/'science.py'
SEED=2026100301

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(n,d):
 p=P/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def entry(command):
 g=read(P/'ROOT_EXECUTION_GATE.json')
 if g.get('approved') is not True or command not in g.get('commands',[]):raise PermissionError('Explicit root command authority required')
 if g.get('actual_fullfit_calls_authorized')!=1 or g.get('epochs')!=12 or g.get('query_labels_authorized') is not False:raise PermissionError('Exactly one legal12step fullfit and noquerylabels')
 manifest=read(P/'SOURCE_MANIFEST.json')
 if sha(P/'SOURCE_MANIFEST.json')!=g.get('source_manifest_sha256'):raise PermissionError('Root exactmanifest required')
 for f,h in manifest['files'].items():
  if sha(P/f)!=h:raise ValueError('Changed newsource '+f)
 for f,h in manifest['external_bindings'].items():
  if sha(f)!=h:raise ValueError('Changed binding '+f)
 import psutil
 avail=psutil.virtual_memory().available/2**30;used=psutil.cpu_count()*psutil.cpu_percent(interval=.5)/100
 if avail<5.9 or used+1>20:raise MemoryError('pre5.9/core20 admission')
 proc=psutil.Process();save(command+'_IDENTITY.json',dict(pid=proc.pid,create_time=proc.create_time(),executable=proc.exe(),cmdline=proc.cmdline(),source_manifest_sha256=sha(P/'SOURCE_MANIFEST.json'),available_gib=avail,busy_cores=used,rootgate_sha256=sha(P/'ROOT_EXECUTION_GATE.json')))
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
 import numpy as np,torch
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 if torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1:raise RuntimeError('native1 verified')
 sys.path.insert(0,str(KIT));rt=mod('latest_full_rt',KIT/'t2/runtime.py');helper=mod('latest_w07',KIT/'export_requested_e235.py');science=mod('latest_science',SCI)
 def guard():
  if psutil.virtual_memory().available/2**30<5:raise MemoryError('Runtime5GiB reserve')
  if psutil.cpu_count()*psutil.cpu_percent(interval=None)/100>20:raise RuntimeError('Sampled total20cap')
 return np,torch,rt,helper,science,guard

def query(rt):
 f=rt.read_frame(KIT/'data','test')
 if len(f)!=322 or not f.sample_id.is_unique or any(k in f.columns for k in ('tap_iron','tap_time_len')):raise ValueError('targetfree322')
 return f

def fit():
 if (P/'FIT_STARTED.json').exists():raise RuntimeError('Onefit already started; nofitretry')
 np,torch,rt,helper,s,guard=entry('fit');save('FIT_STARTED.json',{'time_ns':time.time_ns(),'fullfit_calls':1})
 f=rt.read_frame(KIT/'data','train');x=f[rt.FEATURES].to_numpy(float);y=f[['tap_iron','tap_time_len']].to_numpy(float)
 with np.load(R/'data/dataset.npz',allow_pickle=False) as d:
  if not(np.array_equal(x,d['X']) and np.array_equal(y,d['y']) and np.array_equal(f.sample_id.to_numpy(),d['ids'])):raise ValueError('Exactfull2754data/order')
 with np.load(KIT/'evidence/full_training_row_excluding_baseline.npz',allow_pickle=False) as d:p=d['parent'].copy()
 if x.shape!=(2754,22) or p.shape!=(2754,2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal2754cachedparent')
 settings={**s.FIXED,'arm':'unadapted','epochs':12}
 result=s.fit_predict({'arm':'unadapted'},x,y,p,x[:1],p[:1],rt.FEATURES,SEED,selected_settings=settings,callback=guard)
 # Preserve every returned result before optional qualification.
 result['model'].save(P/'model.pt');save('CURVES.json',result['curves']);save('DIAGNOSTICS.json',result['diagnostics']);save('SETTINGS.json',result['selected_settings'])
 np.savez_compressed(P/'TRAIN_PROBE.npz',x=x[:5],parent=p[:5],expected=result['model'].predict(x[:5],p[:5]))
 d=result['diagnostics']
 if result['selected_settings']!=settings or d['optimizer_updates']!=12 or d['training_VJP_calls']!=24:raise ValueError('Fixed12/24VJP qualification')
 guard();q=query(rt);qp=helper.w07(q,KIT,rt);expected=result['model'].predict(q[rt.FEATURES].to_numpy(float),qp);np.save(P/'EXPECTED322.npy',expected)
 save('FIT_COMPLETE.json',{'fit_calls':1,'epochs':12,'updates':12,'training_VJPs':24,'source_sha256':sha(SCI),'model_sha256':sha(P/'model.pt'),'fulltraining_only':True,'query_labels_used':False,'serving_parent':'complete_frozen_W07','expected_sha256':sha(P/'EXPECTED322.npy'),'fit_worker_must_exit_before_cold':True})

def cold():
 np,torch,rt,helper,s,guard=entry('cold');receipt=read(P/'FIT_COMPLETE.json')
 if receipt['model_sha256']!=sha(P/'model.pt'):raise ValueError('Persistedmodelbinding')
 model=s.Model.load(P/'model.pt')
 with np.load(P/'TRAIN_PROBE.npz',allow_pickle=False) as d:
  if not np.array_equal(model.predict(d['x'],d['parent']),d['expected']):raise ValueError('Freshcold trainingprobe')
 guard();q=query(rt);parent=helper.w07(q,KIT,rt);prediction=model.predict(q[rt.FEATURES].to_numpy(float),parent);expected=np.load(P/'EXPECTED322.npy',allow_pickle=False)
 if not np.array_equal(prediction,expected):raise ValueError('FreshcoldfullW07/322prediction differs')
 if not np.isfinite(prediction).all() or (prediction<=0).any() or not np.array_equal(prediction[:,0],parent[:,0]):raise ValueError('FinitepositiveIronparent')
 package=P/'package';package.mkdir(exist_ok=True);rt.write_result(package/'result.csv',q.sample_id,prediction)
 data=(package/'result.csv').read_bytes()
 for old in [KIT.parent/'package/求放过_bf_tap_predict_round2.zip',R/'releases/information_candidate/package/求放过_bf_tap_predict_round2.zip']:
  with zipfile.ZipFile(old) as z:
   if hashlib.sha256(z.read('result.csv')).hexdigest()==hashlib.sha256(data).hexdigest():raise ValueError('Oldpackage duplicate')
 zpath=package/'求放过_bf_tap_predict_round2.zip'
 with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('result.csv',data)
 with zipfile.ZipFile(zpath) as z:
  if z.namelist()!=['result.csv'] or z.testzip() is not None or z.read('result.csv')!=data:raise ValueError('ZIPcontent')
 save('COLD_VERIFICATION.json',{'status':'NEW_FIXED12_FULLFIT_FRESH_COLD_PACKAGE_COMPLETE_NO_OFFICIAL_GAIN_CLAIM','rows':322,'source_sha256':sha(SCI),'model_sha256':sha(P/'model.pt'),'zip_sha256':sha(zpath),'csv_sha256':sha(package/'result.csv'),'same_order_fresh_cold_exact':True,'Iron_parent_exact':True,'actual_fits_in_cold':0,'query_labels_used':False,'official_score':None,'automatic_upload':False,'crossfold_gain_not_established_by_fullfit':True,'dedup_scope':'E235 andIC01 exactCSV only; root additionalhistoricalaudit required'})

if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1] not in ('fit','cold'):raise ValueError('fit orcold explicit')
 try:{'fit':fit,'cold':cold}[sys.argv[1]]()
 except BaseException as e:
  if not (P/'FAILURE.json').exists():save('FAILURE.json',{'error':repr(e),'command':sys.argv[1],'time_ns':time.time_ns()})
  else:save('FAILURE_'+str(time.time_ns())+'.json',{'error':repr(e),'command':sys.argv[1]})
  raise
