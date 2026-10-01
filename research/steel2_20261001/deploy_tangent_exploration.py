"""One weak C093 exploration ticket, trained before the delivery checkpoint.

Selection: median of frozen original development internal enable decisions.
All fitting uses official training rows. Final inference uses only features and
the retained frozen W07 parent; no test centering, labels or official score.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import zipfile
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import joblib
import torch
import deploy_exploration as base

ROOT=Path(__file__).resolve().parent
RELEASE=ROOT.parent.parent/'releases/steel2_20261001_22'
NAME='C093_TargetScoreTangent'


def load(path,kit):
    sys.path.insert(0,str(kit))
    mod=base.module('portable_tangent_model',kit/'warm_tangent_lad.py')
    body=base.module('portable_tangent_body',kit/'warm_channel_coupling.py')
    payload=joblib.load(path)
    if payload['schema']!='warm_tangent_lad_v1':raise ValueError('Wrong tangent artifact')
    model=mod.WarmTangentLAD.__new__(mod.WarmTangentLAD);model.__dict__.update(payload['state'])
    body_path=path.with_name(payload['body_file']);b=joblib.load(body_path)
    model.body=body.WarmChannelCoupling.__new__(body.WarmChannelCoupling);model.body.__dict__.update(b['state'])
    model.body.config['warm_source_path']=str(kit/'source/distribution.py')
    model.body.construct()
    model.body.coupling.load_state_dict({k:torch.tensor(v) for k,v in b['weights'].items()})
    return model


def infer(kit,out):
    manifest=base.read(kit/'TANGENT_FREEZE.json')
    model_path=kit/'tangent'/f'{NAME}.joblib'
    for item in manifest['model_files']:
        if base.sha(kit/item['path'])!=item['sha256']:raise ValueError('Frozen model changed')
    rt=base.module('tangent_runtime',kit/'t2/runtime.py')
    test=rt.read_frame(kit/'data','test')
    socket.socket=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('Offline only'))
    parent=base.w07(test,kit,rt);model=load(model_path,kit)
    prediction=model.predict(test[rt.FEATURES].to_numpy(float),parent)
    if not np.isfinite(prediction).all() or (prediction<=0).any() or not np.array_equal(prediction[:,0],parent[:,0]):raise ValueError('Invalid tangent prediction')
    out=Path(out);dest=out/NAME;dest.mkdir(parents=True,exist_ok=True)
    csv=dest/'result.csv';rt.write_result(csv,test.sample_id,prediction)
    archive=dest/'求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:z.write(csv,'result.csv')
    with zipfile.ZipFile(archive) as z:
        if z.namelist()!=['result.csv'] or z.read('result.csv')!=csv.read_bytes():raise ValueError('Wrong archive structure')
    record={'candidate':NAME,'zip':str(archive),'rows':len(test),'csv_sha256':base.sha(csv),'zip_sha256':base.sha(archive),
            'mean_abs_time_difference_from_W07':float(np.abs(prediction[:,1]-parent[:,1]).mean()),
            'mean_time_difference_from_W07':float((prediction[:,1]-parent[:,1]).mean()),
            'official_score':None,'test_labels_used':False,'network_disabled':True,
            'scope':'Weak exploratory candidate; tiny mixed dev evidence, no claim of official gain'}
    base.save(out/'TANGENT_CANDIDATE_INDEX.json',record);return record


def train():
    settings=base.read(ROOT/'SETTINGS.json')
    from datetime import datetime,timezone
    if datetime.now(timezone.utc)>=datetime.fromisoformat(settings['no_new_training_after']):raise RuntimeError('New training closed')
    source_kit=RELEASE/'MODEL_REPRODUCTION';kit=RELEASE/'TANGENT_MODEL_REPRODUCTION'
    if kit.exists():raise RuntimeError('Do not overwrite existing tangent kit')
    selections=[base.read(p) for p in sorted((ROOT/'results').glob('S2_C093*__dev*.json'))]
    if len(selections)!=3 or any(d['outer_labels_used_for_selection'] for d in selections):raise ValueError('Incomplete frozen development selections')
    enabled=int(np.median([d['selected_epochs'] for d in selections]))
    if enabled!=1:raise RuntimeError('Development selections do not enable tangent deployment')
    config=base.read(ROOT/'jobs'/(selections[0]['job_id']+'.json'))['config']
    config={**config,'coupling':'bilinear','readout':'direct'}
    shutil.copytree(source_kit,kit)
    for name in ('warm_tangent_lad.py','warm_channel_coupling.py','deploy_tangent_exploration.py'):
        shutil.copyfile(ROOT/name,kit/name)
    rt=base.module('tangent_training_runtime',kit/'t2/runtime.py')
    frame=rt.read_frame(kit/'data','train')
    x=frame[rt.FEATURES].to_numpy(float);y=frame[['tap_iron','tap_time_len']].to_numpy(float)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:
        if not np.array_equal(x,z['X']) or not np.array_equal(y,z['y']) or not np.array_equal(frame.sample_id,z['ids']):raise ValueError('Official train scope changed')
    parent=base.w07(frame.drop(columns=['tap_iron','tap_time_len']),kit,rt)
    source=kit/'source/distribution.py';checkpoint=kit/'models/pool_base_260975.pt'
    if torch.load(checkpoint,map_location='cpu',weights_only=True)['source_sha256']!=base.sha(source):raise ValueError('Original expert source differs')
    config.update(warm_checkpoint_path=str(checkpoint),warm_checkpoint_sha256=base.sha(checkpoint),warm_source_path=str(source),warm_source_sha256=base.sha(source))
    sys.path.insert(0,str(kit));mod=base.module('full_train_tangent',kit/'warm_tangent_lad.py')
    fixed={'epochs':1,'tangent_target':'expert','basis_selection':'target_score'}
    freeze={'id':NAME,'config':config,'selected_settings':fixed,'rule':'Median original three development internal enable decisions [1,0,1]; no confirmation/official tuning',
            'selection_source_hashes':[d['source_hash'] for d in selections],'full_training_rows':2754,'training_data_sha256':base.sha(ROOT/'data/dataset.npz'),
            'test_inputs_passed_to_fit':False,'test_labels_used':False,'official_scores_used':False,'local_evidence_tiny_and_mixed':True,
            'frozen_at':datetime.now(timezone.utc).isoformat()}
    base.save(kit/'TANGENT_FREEZE.json',freeze)
    trained=mod.fit_predict(config,x,y,parent,x[:1],parent[:1],rt.FEATURES,261001,selected_settings=fixed)
    dest=kit/'tangent'/f'{NAME}.joblib';dest.parent.mkdir(exist_ok=True);trained['model'].save(dest)
    freeze['model_files']=[{'path':p.relative_to(kit).as_posix(),'sha256':base.sha(p)} for p in (dest,dest.with_name(dest.name+'.body'))]
    freeze['fit_finished_at']=datetime.now(timezone.utc).isoformat();freeze['fit_curves']=trained['curves'];base.save(kit/'TANGENT_FREEZE.json',freeze)
    first=infer(kit,RELEASE/'packages');second=infer(kit,RELEASE/'tangent_verification_repeat')
    if first['csv_sha256']!=second['csv_sha256']:raise ValueError('Tangent inference not repeatable')
    base.save(RELEASE/'TANGENT_DELIVERY_INDEX.json',{'candidate':first,'model_kit':str(kit),'repeat_inference_byte_identical':True,
             'local_dev_delta_mean':float(np.mean([d['metrics']['score_delta_vs_same_local_parent'] for d in selections])),
             'actual_inference_reproducibility_only':True,'official_best_unchanged':96.513})
    return first


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['train','infer']);parser.add_argument('--kit',type=Path);parser.add_argument('--out',type=Path);args=parser.parse_args()
    print(json.dumps(train() if args.command=='train' else infer(args.kit,args.out),ensure_ascii=False),flush=True)
