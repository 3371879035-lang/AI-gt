"""Freeze and fully refit an experimental full-replacement two-target ZIP.

No official score, test feature or submitted prediction is used in training.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,csv,io,pickle,subprocess,sys,time,zipfile,json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from models import JointKernel
from common import ROOT,read,write,sha,offline
OFFICIAL=Path('D:/AI+钢铁/repro_repo/work/v20y_final_20260926/data')
DELIVERY=ROOT.parent/'delivery/JointKernel_FullReplacement'
FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
def train(data,out,template=None):
    if out.exists():raise FileExistsError('Do not overwrite frozen full models')
    if template is None:
        review=read(ROOT/'OUTER_FREEZE.json');members=[j for j in review['jobs']]
        if len(members)!=3 or any(j['config']['id']!='J_learned' for j in members):raise ValueError('Inspect actual inner-selected recipes before export')
        frozen=dict(config=members[0]['config'],member_steps=[j['fixed_steps'] for j in members],seed=20261002,member_weights=[1/3]*3,all_targets_fully_replaced=True,T2_or_C063_prediction_used_as_input=False,
            local_outer_mean_delta_against_T2=read(ROOT/'OUTER_REVIEW.json')['families'][0]['mean_delta'],selection_is_reused_development=True,official_score=None)
        sources=read(ROOT/'SESSION.json')['sources']
        frozen['source_hashes']=sources;frozen['expected_train_hashes']={n:sha(data/n) for n in ['train_samples.csv','train_features.csv']}
    else:
        frozen=read(template);sources=frozen['source_hashes']
        for n,h in frozen['expected_train_hashes'].items():
            if sha(data/n)!=h:raise ValueError('Re-training CSV differs from the frozen official source')
    out.mkdir(parents=True);write(out/'FROZEN_RECIPE.json',frozen)
    # Freeze the actual recipe before opening any test feature file.
    for n,h in sources.items():
        if sha(ROOT/n)!=h:raise ValueError('Original frozen source changed')
    samples=pd.read_csv(data/'train_samples.csv',dtype={'sample_id':str});features=pd.read_csv(data/'train_features.csv',dtype={'sample_id':str})
    if not samples.sample_id.is_unique or not features.sample_id.is_unique:raise ValueError('Duplicate training identity')
    frame=samples.merge(features,on='sample_id',sort=False,validate='one_to_one');x=frame[FEATURES].to_numpy(float);y=frame[['tap_iron','tap_time_len']].to_numpy(float)
    if len(frame)!=2754 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Official full-data boundary')
    if template is None:
        bank=np.load('D:/AI+钢铁/research/context_dream_20261001/data/dataset.npz')
        if not np.array_equal(x,bank['X']) or not np.array_equal(y,bank['y']) or not np.array_equal(frame.sample_id.to_numpy(str),bank['ids']):raise ValueError('Full source does not match audited official data')
    offline();records=[];started=time.monotonic()
    with threadpool_limits(1):
        for steps in sorted(set(frozen['member_steps'])):
            model=JointKernel(frozen['config']);history=model.fit(x,y,fixed=steps,seed=frozen['seed']);path=out/f'model_{steps}.pkl';path.write_bytes(pickle.dumps(model,protocol=5))
            probe=model.predict(x[:8]);restored=pickle.loads(path.read_bytes());assert np.array_equal(probe,restored.predict(x[:8]))
            write(out/f'FIT_CURVES_{steps}.json',history['curves']);records.append(dict(steps=steps,model_file=path.name,model_sha256=sha(path),fit_rows=len(x),query_labels_absent=True))
            print('full official2754 fit steps '+str(steps),flush=True)
    write(out/'TRAIN_FULL.json',dict(models=records,source_hashes=sources,official_source_hashes={n:sha(data/n) for n in ['train_samples.csv','train_features.csv']},seconds=time.monotonic()-started,test_files_read=False,official_feedback_used=False,distinct_models=len(records),recipe_members=len(frozen['member_steps'])))
def inference(data,models,dest):
    recipe=read(models/'FROZEN_RECIPE.json');meta=read(models/'TRAIN_FULL.json')
    for n,h in meta['source_hashes'].items():
        if sha(ROOT/n)!=h:raise ValueError('Inference source mismatch')
    samples=pd.read_csv(data/'test_samples.csv',dtype={'sample_id':str});features=pd.read_csv(data/'test_features.csv',dtype={'sample_id':str})
    if set(samples.columns)!={'sample_id','spout_no'} or set(features.columns)!={'sample_id'}|set(FEATURES[:-1]):raise ValueError('Test file has unexpected or target fields')
    if len(samples)!=322 or not samples.sample_id.is_unique or not features.sample_id.is_unique:raise ValueError('Test IDs')
    if set(samples.sample_id)!=set(features.sample_id):raise ValueError('Sample/feature mismatch')
    d=samples.merge(features,on='sample_id',sort=False,validate='one_to_one');x=d[FEATURES].to_numpy(float);offline();pred={}
    with threadpool_limits(1):
        for m in meta['models']:
            path=models/m['model_file']
            if sha(path)!=m['model_sha256']:raise ValueError('Unverified fitted model')
            pred[m['steps']]=pickle.loads(path.read_bytes()).predict(x)
    p=sum(w*pred[s] for w,s in zip(recipe['member_weights'],recipe['member_steps']))
    if p.shape!=(322,2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid submission output')
    f=io.StringIO(newline='');w=csv.writer(f,lineterminator='\n');w.writerow(['sample_id','pred_tap_iron','pred_tap_time_len'])
    for sid,v in zip(d.sample_id,p):w.writerow([sid,f'{v[0]:.10f}',f'{v[1]:.10f}'])
    dest.mkdir(parents=True,exist_ok=False);payload=f.getvalue().encode('utf-8');(dest/'result.csv').write_bytes(payload)
    path=dest/'求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('result.csv',payload)
    with zipfile.ZipFile(path) as z:assert z.namelist()==['result.csv'] and z.testzip() is None
    write(dest/'INFERENCE.json',dict(rows=322,columns=['sample_id','pred_tap_iron','pred_tap_time_len'],zip_sha256=sha(path),csv_sha256=sha(dest/'result.csv'),test_labels_available=False,full_target_replacement=True,official_score=None))
def verify(data,models,dest):
    replay=dest.parent/'FreshProcessReplay'
    p=subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'infer','--data',str(data),'--models',str(models),'--out',str(replay)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',timeout=180)
    if p.returncode:raise RuntimeError(p.stderr)
    assert (dest/'result.csv').read_bytes()==(replay/'result.csv').read_bytes()
    prior=Path('C:/Users/huani/Desktop/Steel_Final5_20261001_2325/01_Codex1_C063_Bilinear/求放过_bf_tap_predict_round2.zip')
    with zipfile.ZipFile(prior) as z:old=pd.read_csv(io.BytesIO(z.read('result.csv')),dtype={'sample_id':str})
    new=pd.read_csv(dest/'result.csv',dtype={'sample_id':str});old=old.set_index('sample_id').loc[new.sample_id];cols=['pred_tap_iron','pred_tap_time_len'];delta=abs(new[cols].to_numpy()-old[cols].to_numpy())
    write(models/'DELIVERY_VERIFICATION.json',dict(offline_fresh_process_csv_byte_equal=True,mean_absolute_target_change_vs_C063=delta.mean(0).tolist(),max_absolute_target_change_vs_C063=delta.max(0).tolist(),change_is_not_accuracy=True,rows=322,source_recipe_frozen_before_test_features=True,local_outer_mean_delta_against_T2=read(models/'FROZEN_RECIPE.json')['local_outer_mean_delta_against_T2'],official_score=None,submission_zip=str(dest/'求放过_bf_tap_predict_round2.zip')))
    print(json.dumps(read(models/'DELIVERY_VERIFICATION.json'),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','infer','verify']);p.add_argument('--data',type=Path,default=OFFICIAL);p.add_argument('--models',type=Path,default=DELIVERY/'models');p.add_argument('--out',type=Path,default=DELIVERY/'submission');p.add_argument('--recipe-template',type=Path);a=p.parse_args()
    if a.mode=='train':train(a.data,a.models,a.recipe_template)
    elif a.mode=='infer':inference(a.data,a.models,a.out)
    else:verify(a.data,a.models,a.out)
