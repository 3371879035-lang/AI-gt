"""Freeze three explicitly weak full-training candidates; never fit test rows."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, shutil, socket, zipfile
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import joblib
import torch

ROOT=Path(__file__).resolve().parent
RELEASE=ROOT.parent.parent/'releases/steel2_20261001_22'
SOURCE_KIT=ROOT.parent.parent/'baseline_96p513/MODEL_REPRODUCTION'
IDS=['C062_Attention','C063_Bilinear','C064_AttentionPC']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8'))
def save(path,data):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def frames(kit):
    rt=module('exploration_runtime',kit/'t2/runtime.py')
    return rt,rt.read_frame(kit/'data','train'),rt.read_frame(kit/'data','test')

def w07(frame,kit,rt):
    helper=module('exploration_base',kit/'base_inference.py')
    t2,parts=rt.predict_frame(frame,models=kit/'t2/models',return_parts=True)
    c=read(kit/'FROZEN_SELECTION.json')['candidates'][0]
    assert c['kind']=='w07b' and c['test_batch_mean_neutralisation_removed']
    members=np.array([helper.predict_member(kit/'models'/f'{q["rebuilt_job"]}.pt',frame)
                      if 'rebuilt_job' in q else parts['expert_times'][rt.SEEDS.index(q['seed'])]
                      for q in c['members']])
    time=.5*(.7*parts['actual_baseline_time']+.3*members[c['roles']['base6']].mean(0))
    time+=.5*members[c['roles']['top16']].mean(0)-c['training_only_calibration_minutes']
    return np.c_[t2[:,0],time]

def load_adapter(path,kit):
    mod=module('deployed_warm_channel',kit/'warm_channel_coupling.py')
    data=joblib.load(path);assert data['schema']=='warm_channel_coupling_v1'
    obj=mod.WarmChannelCoupling.__new__(mod.WarmChannelCoupling);obj.__dict__.update(data['state'])
    obj.config['warm_source_path']=str(kit/'source/distribution.py')
    if data['weights'] is not None:
        obj.construct();obj.coupling.load_state_dict({k:torch.tensor(v) for k,v in data['weights'].items()})
    return obj

def inference(kit,out):
    rt,_,test=frames(kit)
    socket.socket=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('Offline only'))
    parent=w07(test,kit,rt);x=test[rt.FEATURES].to_numpy(float)
    manifest=read(kit/'DEPLOYMENT_FREEZE.json');records=[]
    for item in manifest['candidates']:
        model=load_adapter(kit/'adapters'/f'{item["id"]}.joblib',kit)
        prediction=model.predict(x,parent)
        assert np.isfinite(prediction).all() and (prediction>0).all()
        assert np.array_equal(prediction[:,0],parent[:,0])
        dest=Path(out)/item['id'];dest.mkdir(parents=True,exist_ok=True)
        csvpath=dest/'result.csv';rt.write_result(csvpath,test.sample_id,prediction)
        archive=dest/'求放过_bf_tap_predict_round2.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:z.write(csvpath,'result.csv')
        with zipfile.ZipFile(archive) as z:
            assert z.namelist()==['result.csv'] and z.read('result.csv')==csvpath.read_bytes()
        records.append({'candidate':item['id'],'zip':str(archive),'csv_sha256':sha(csvpath),'zip_sha256':sha(archive),
                        'rows':len(test),'mean_abs_time_difference_from_W07':float(np.abs(prediction[:,1]-parent[:,1]).mean()),
                        'mean_time_difference_from_W07':float((prediction[:,1]-parent[:,1]).mean()),
                        'labels_used_for_inference':False,'network_disabled':True,'official_score':None,
                        'scope':'Exploratory submission; local effect tiny/unconfirmed, not predicted official improvement'})
    save(Path(out)/'CANDIDATE_INDEX.json',{'candidates':records})
    return records

def train():
    kit=RELEASE/'MODEL_REPRODUCTION';kit.parent.mkdir(parents=True,exist_ok=True)
    if kit.exists():raise RuntimeError('Refuse to overwrite an existing deployment kit')
    shutil.copytree(SOURCE_KIT,kit)
    shutil.copyfile(ROOT/'warm_channel_coupling.py',kit/'warm_channel_coupling.py')
    # Only original expert-objective implementation is allowed in these tickets.
    assert 'composition_lad' not in (kit/'warm_channel_coupling.py').read_text('utf-8')
    shutil.copyfile(Path(__file__),kit/'deploy_exploration.py')
    for kind in ('train','test'):
        archive=ROOT.parent.parent/'baseline_96p513'/f'复赛_{kind}.zip'
        with zipfile.ZipFile(archive) as z:
            for suffix in ('samples','features'):
                member=f'复赛_{kind}/{kind}_{suffix}'+('(1)' if kind=='test' else '')+'.csv'
                target=kit/'data'/f'{kind}_{suffix}.csv';target.parent.mkdir(exist_ok=True)
                target.write_bytes(z.read(member))
    configs=[]
    for number,name in zip(('062','063','064'),IDS):
        paths=sorted((ROOT/'results').glob(f'S2_C{number}_*__261001__dev*.json'))
        if len(paths)!=3:raise ValueError('Expected three completed development selections')
        results=[read(p) for p in paths]
        assert all(q['outer_labels_used_for_selection'] is False for q in results)
        epochs=int(np.median([q['selected_epochs'] for q in results]))
        config=read(ROOT/'jobs'/f'{results[0]["job_id"]}.json')['config']
        configs.append({'id':name,'epochs':epochs,'seed':261001,'config':config,
                        'epoch_rule':'median of the three original seed261001 internal development selections; confirmation and official scores excluded',
                        'selection_sources':[{'path':str(p),'sha256':sha(p),'epochs':q['selected_epochs']} for p,q in zip(paths,results)]})
    save(kit/'DEPLOYMENT_FREEZE.json',{'candidates':configs,'full_training_rows':2754,'fit_only_train':True,'test_features_only_for_inference':True})
    rt,frame,test=frames(kit);x=frame[rt.FEATURES].to_numpy(float);y=frame[['tap_iron','tap_time_len']].to_numpy(float)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:
        assert np.array_equal(x,d['X']) and np.array_equal(y,d['y']) and np.array_equal(frame.sample_id.to_numpy(),d['ids'])
    parent=w07(frame.drop(columns=['tap_iron','tap_time_len']),kit,rt)
    # Full-data deployment functions are used only here, never for held-out evaluation.
    mod=module('full_training_warm_channel',kit/'warm_channel_coupling.py')
    checkpoint=kit/'models/pool_base_260975.pt';source=kit/'source/distribution.py'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['source_sha256']==sha(source)
    for item in configs:
        config={**item['config'],'warm_checkpoint_path':str(checkpoint),'warm_checkpoint_sha256':sha(checkpoint),
                'warm_source_path':str(source),'warm_source_sha256':sha(source)}
        fixed={'epochs':item['epochs'],'coupling':config['coupling'],'readout':config['readout']}
        result=mod.fit_predict(config,x,y,parent,x[:1],parent[:1],rt.FEATURES,item['seed'],selected_settings=fixed)
        path=kit/'adapters'/f'{item["id"]}.joblib';path.parent.mkdir(exist_ok=True);result['model'].save(path)
        save(kit/'evidence'/f'{item["id"]}_full_training.json',{'fixed_epochs':item['epochs'],'curves':result['curves'],
             'training_data_sha256':sha(ROOT/'data/dataset.npz'),'test_labels_used':False,'official_scores_used':False,
             'model_sha256':sha(path),'query_data_not_passed_to_fit':True,'full_training_in_sample_error_is_not_validation':True})
        print(json.dumps({'candidate':item['id'],'state':'full_training_completed','epochs':item['epochs']},ensure_ascii=False),flush=True)
    first=inference(kit,RELEASE/'packages');second=inference(kit,RELEASE/'verification_repeat')
    assert [x['csv_sha256'] for x in first]==[x['csv_sha256'] for x in second]
    assert len(set(x['csv_sha256'] for x in first))==3
    save(RELEASE/'DELIVERY_INDEX.json',{'state':'THREE_EXPLORATORY_TICKETS_READY','candidates':first,'repeat_inference_byte_identical':True,
         'fit_scope':'official train only,2754rows','selection_scope':'development internal only; frozen before full training',
         'historical_confirmation_c063_negative_or_zero':True,'all_are_weak_exploratory_candidates':True,'organizer_approval':False})
    print(json.dumps({'state':'READY','release':str(RELEASE),'candidates':first},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('train','infer'));p.add_argument('--kit');p.add_argument('--out');a=p.parse_args()
    if a.command=='train':train()
    else:print(json.dumps(inference(Path(a.kit),Path(a.out)),ensure_ascii=False))
