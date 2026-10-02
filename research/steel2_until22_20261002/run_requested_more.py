"""Offline, features-only reconstruction of two additional Oct2 candidates."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,socket,sys,zipfile
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def main():
    p=argparse.ArgumentParser();p.add_argument('--kit',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--data',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    kit=a.kit;sys.path.insert(0,str(kit));torch.set_num_threads(1)
    for name,digest in json.loads((kit/'MORE_ARTIFACT_MANIFEST.json').read_text('utf-8')).items():
        if sha(kit/name)!=digest:raise ValueError('Artifact changed: '+name)
    rt=module('_more_inference_runtime',kit/'t2/runtime.py')
    helper=module('_more_w07_helper',kit/'export_requested_e235.py')
    warm=module('_more_inference_member',kit/'member_objective.py')
    socket.socket=lambda *args,**kwargs: (_ for _ in ()).throw(RuntimeError('Offline inference only'))
    frame=rt.read_frame(a.data or kit/'data','test');assert len(frame)==322 and frame.sample_id.is_unique
    parent=helper.w07(frame,kit,rt);records=[]
    freeze=json.loads((kit/'MORE_DEPLOYMENT_FREEZE.json').read_text('utf-8'))
    for item in freeze['candidates']:
        model=warm.JointExperts.load(kit/'adapters'/f'{item["id"]}.joblib')
        pred=model.predict(frame[rt.FEATURES].to_numpy(float),parent)
        assert np.isfinite(pred).all() and (pred>0).all() and np.array_equal(pred[:,0],parent[:,0])
        dest=a.out/item['id'];dest.mkdir(parents=True,exist_ok=True);csv=dest/'result.csv'
        rt.write_result(csv,frame.sample_id,pred);archive=dest/'求放过_bf_tap_predict_round2.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            info=zipfile.ZipInfo('result.csv',date_time=(2026,10,2,22,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,csv.read_bytes())
        with zipfile.ZipFile(archive) as z:assert z.namelist()==['result.csv'] and z.testzip() is None
        record={'candidate':item['id'],'zip':str(archive),'zip_sha256':sha(archive),'csv_sha256':sha(csv),
            'rows':322,'fixed_epochs':model.epochs,'initial_local_mean_delta':item['local_mean_delta'],
            'initial_local_fold_deltas':[q['same_parent_local_delta'] for q in item['selection_sources']],
            'iron_exact_parent':True,'mean_abs_time_change_raw_unit':float(abs(pred[:,1]-parent[:,1]).mean()),
            'mean_signed_time_change_raw_unit':float((pred[:,1]-parent[:,1]).mean()),'test_labels_used':False,
            'official_feedback_used':False,'network_disabled':True,'official_score':None,'robust_gain_claimed':False}
        (dest/'VERIFICATION.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n','utf-8')
        records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    assert len({q['csv_sha256'] for q in records})==len(records)
    (a.out/'CANDIDATE_INDEX.json').write_text(json.dumps({'candidates':records},ensure_ascii=False,indent=2)+'\n','utf-8')
if __name__=='__main__':main()
