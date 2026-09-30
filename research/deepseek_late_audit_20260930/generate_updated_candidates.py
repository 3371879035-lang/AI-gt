"""Generate five risk candidates offline from model parameters, never reference CSVs."""
from pathlib import Path
import sys,os,json,hashlib,importlib.util,socket,zipfile
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,joblib,torch,ssl
torch.set_num_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    kit=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    data=Path(sys.argv[2]) if len(sys.argv)>2 else kit/'data'
    out=Path(sys.argv[3]) if len(sys.argv)>3 else kit/'packages'
    helper=load_module('late_candidate_base',kit/'base_inference.py')
    rt=load_module('late_candidate_t2',kit/'t2/runtime.py')
    socket.socket=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('Offline inference; network disabled'))
    frame=rt.read_frame(data,'test');assert len(frame)==322
    parent,parts=rt.predict_frame(frame,models=kit/'t2/models',return_parts=True)
    frozen=json.loads((kit/'FROZEN_SELECTION.json').read_text('utf-8'))
    times=[]
    for c in frozen['candidates'][:3]:
        if c['kind']=='world':t=np.mean([helper.predict_member(kit/'models'/f'{j}.pt',frame) for j in c['jobs']],axis=0)
        else:
            m=np.array([helper.predict_member(kit/'models'/f'{q["rebuilt_job"]}.pt',frame) if 'rebuilt_job' in q else parts['expert_times'][rt.SEEDS.index(q['seed'])] for q in c['members']])
            t=.5*(.7*parts['actual_baseline_time']+.3*m[c['roles']['base6']].mean(0))+.5*m[c['roles']['top16']].mean(0)-c['training_only_calibration_minutes']
        times.append(t)
    e,a=joblib.load(kit/'t2/models/v20y.joblib').parents(frame)
    e=np.array([[float(f'{v:.10f}') for v in row] for row in e]);a=np.array([[float(f'{v:.10f}') for v in row] for row in a])
    iron=e[:,0]+3.5*(a[:,0]-e[:,0])
    predictions=[np.c_[parent[:,0],t] for t in times]+[np.c_[iron,parent[:,1]],np.c_[iron,times[0]]]
    names=[c['id'] for c in frozen['candidates'][:3]]+['04_IronK3p5_Parameter_Rebuilt','05_IronK3p5_x_W07bTrainCal_Rebuilt']
    records=[]
    for name,p in zip(names,predictions):
        assert np.isfinite(p).all() and (p>0).all();dest=out/name;dest.mkdir(parents=True,exist_ok=True)
        result=dest/'result.csv';rt.write_result(result,frame.sample_id,p)
        archive=dest/'求放过_bf_tap_predict_round2.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:z.write(result,'result.csv')
        with zipfile.ZipFile(archive) as z:assert z.namelist()==['result.csv']
        records.append({'candidate':name,'rows':322,'csv_sha256':sha(result),'zip_sha256':sha(archive),'zip':str(archive),
            'mean_absolute_iron_change_tons':float(np.mean(abs(p[:,0]-parent[:,0]))),
            'mean_absolute_time_change_minutes':float(np.mean(abs(p[:,1]-parent[:,1]))),
            'test_labels_used':False,'test_batch_calibration_used':False,'cached_predictions_used_for_inference':False,'network_disabled':True,
            'parameter_inference_only':True,'official_score':None,'fresh_independent_validation_score_claimed':False,
            'official_data_update_origin_documentation_pending':True})
    assert len(set(r['csv_sha256'] for r in records))==5
    report={'candidates':records,'test_data_read_only_for_feature_inference':True,'iron_extrapolation_coefficient_in_new_candidates':3.5,
        'notice':'These are rebuilt risk versions. Original DeepSeek W07b batch calibration is removed; old ticket hashes and proxy validation claims do not apply.'}
    out.mkdir(parents=True,exist_ok=True);(out/'CANDIDATE_INDEX.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
