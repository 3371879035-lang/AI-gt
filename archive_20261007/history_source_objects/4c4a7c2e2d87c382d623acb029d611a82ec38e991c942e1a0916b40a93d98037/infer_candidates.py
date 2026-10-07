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
    import socket
    socket.socket=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('Inference network disabled'))
    torch.set_num_threads(1)
    spec=importlib.util.spec_from_file_location('candidate_full_t2',REPO/'research/overnight_20260930/canonical_source/runtime.py');rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
    full=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction'
    frame=rt.read_frame(full/'data','test');parent,parts=rt.predict_frame(frame,models=full/'models',return_parts=True)
    frozen=json.loads((ROOT/'FROZEN_SELECTION.json').read_text('utf-8'));results=[];predictions=[]
    for c in frozen['candidates']:
        if c['kind']=='world':time=np.mean([predict_member(ROOT/'models'/f'{j}.pt',frame) for j in c['jobs']],axis=0)
        else:
            members=[]
            for m in c['members']:
                if 'rebuilt_job' in m:time=predict_member(ROOT/'models'/f'{m["rebuilt_job"]}.pt',frame)
                else:time=parts['expert_times'][rt.SEEDS.index(m['seed'])]
                members.append(time)
            members=np.array(members);roles=c['roles']
            time=.5*(.7*parts['actual_baseline_time']+.3*members[roles['base6']].mean(0))+.5*members[roles['top16']].mean(0)
            time=time-float(c['training_only_calibration_minutes'])
        result=np.c_[parent[:,0],time];assert np.isfinite(result).all() and (result>0).all()
        out=ROOT/'packages'/c['id'];out.mkdir(parents=True,exist_ok=True)
        csv=out/'result.csv';rt.write_result(csv,frame.sample_id,result)
        # All files use the official team name; candidate labels belong to folders.
        zp=out/'求放过_bf_tap_predict_round2.zip'
        with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:z.write(csv,'result.csv')
        with zipfile.ZipFile(zp) as z:assert z.namelist()==['result.csv'] and z.read('result.csv')==csv.read_bytes()
        assert frame.sample_id.is_unique and len(frame)==322
        info={'candidate':c['id'],'csv_sha256':sha(csv),'zip_sha256':sha(zp),'zip':str(zp),'rows':322,'ids_match_official_query':True,
            'target_units':['tons','minutes'],'iron_change_max_tons':float(np.max(abs(result[:,0]-parent[:,0]))),
            'time_mean_absolute_change_minutes':float(np.mean(abs(time-parent[:,1]))),'time_mean_signed_change_minutes':float(np.mean(time-parent[:,1])),
            'time_max_absolute_change_minutes':float(np.max(abs(time-parent[:,1]))),'parameter_inference_only':True,'test_labels_used':False,
            'test_batch_calibration_used':False,'network_disabled':True,'official_score':None,'official_data_update_origin_documentation_pending':True}
        save(out/'VERIFICATION.json',info);results.append(info);predictions.append(time)
    assert len(set(v['csv_sha256'] for v in results))==5
    distances=np.array([[np.mean(abs(a-b)) for b in predictions] for a in predictions])
    index={'candidates':results,'pairwise_mean_absolute_time_difference_minutes':distances.tolist(),'order_frozen_before_refits':True,
           'note':'Risk submissions, not predicted official improvements. Rebuilt models replace cached-output-only kits. All model parameters and inference source are stored locally.'}
    save(ROOT/'CANDIDATE_INDEX.json',index)
    print(json.dumps(index,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
