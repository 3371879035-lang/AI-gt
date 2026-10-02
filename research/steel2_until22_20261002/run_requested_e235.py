"""Fresh-process offline reconstruction of the requested E235 candidate."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,socket,sys,zipfile
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def main():
    p=argparse.ArgumentParser();p.add_argument('--kit',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    kit=a.kit;sys.path.insert(0,str(kit));torch.set_num_threads(1)
    manifest=json.loads((kit/'E235_ARTIFACT_MANIFEST.json').read_text('utf-8'))
    for name,digest in manifest.items():
        if sha(kit/name)!=digest:raise ValueError('Inference artifact changed: '+name)
    runtime=module('_requested_e235_offline_runtime',kit/'t2/runtime.py')
    helper=module('_requested_e235_export',kit/'export_requested_e235.py')
    warm=module('_requested_e235_offline_warm',kit/'warm_sharpness.py')
    socket.socket=lambda *args,**kwargs: (_ for _ in ()).throw(RuntimeError('Offline inference only'))
    frame=runtime.read_frame(a.data or kit/'data','test')
    if len(frame)!=322 or not frame.sample_id.is_unique:raise ValueError('Canonical official query expected')
    parent=helper.w07(frame,kit,runtime)
    model=warm.JointExperts.load(kit/'e235_model.joblib')
    prediction=model.predict(frame[runtime.FEATURES].to_numpy(float),parent)
    if not np.isfinite(prediction).all() or (prediction<=0).any():raise ValueError('Invalid submission output')
    if not np.array_equal(prediction[:,0],parent[:,0]):raise ValueError('Iron parent must be unchanged')
    a.out.mkdir(parents=True,exist_ok=True);result=a.out/'result.csv'
    runtime.write_result(result,frame.sample_id,prediction)
    archive=a.out/'求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        info=zipfile.ZipInfo('result.csv',date_time=(2026,10,2,22,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,result.read_bytes())
    with zipfile.ZipFile(archive) as z:
        assert z.namelist()==['result.csv'] and z.testzip() is None and z.read('result.csv')==result.read_bytes()
    report={'candidate':'E235_WarmExpertSharpness_FullRefit','zip':str(archive),'rows':322,
        'zip_sha256':sha(archive),'csv_sha256':sha(result),'fixed_epochs':model.epochs,
        'iron_exact_parent':True,'mean_abs_time_change_raw_unit':float(abs(prediction[:,1]-parent[:,1]).mean()),
        'mean_signed_time_change_raw_unit':float((prediction[:,1]-parent[:,1]).mean()),
        'test_labels_used':False,'official_feedback_used':False,'network_disabled':True,
        'official_score':None,'robust_gain_claimed':False,
        'risk':'Highest initial mean in Oct2 research; failed training-order robustness. Full refit changes the training sample size and initialization weights, not a new validation score.'}
    (a.out/'VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
