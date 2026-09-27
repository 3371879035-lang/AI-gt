"""Export preregistered finalists; no confirmation-driven tuning or online upload.

Weights are not serialized. Frozen source/recipe/data/seeds permit retraining;
these artifacts do not claim separately verified cold-retrain byte identity.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import traceback
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
N=HERE.parent
REPO=N.parents[1]
RUN=N/'runs/night_01'
DATA=N.parent/'v20y_final_20260926/data'
FINALISTS=N/'FINALISTS.json'
FINALISTS_SHA='aa01962303ce11c8a9cc4cf6231f1a553a4a60d0a612125f0b6b9b4171b61b75'
SOURCE_VERSION='377f28de2a6631b8'
N_TRAIN=2754
N_TEST=322
COLS=['sample_id','pred_tap_iron','pred_tap_time_len']
sys.path.insert(0,str(N))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(tmp,path)

@contextmanager
def process_lock(path):
    """OS lock is released on process death; never trust a stale PID file."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+b');handle.seek(0,2)
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:raise RuntimeError('Task already running: '+str(path)) from exc
        yield
    finally:handle.close()

def verify_hashes(mapping):
    for path,digest in mapping.items():
        if sha(path)!=digest:raise ValueError('Frozen input/source changed: '+str(path))

def validate_aggregate(summary,finalist_id,matching):
    if summary['finalists_sha256']!=FINALISTS_SHA or not summary['aggregation_frozen_before_confirmation']:raise ValueError('Confirmation aggregation declaration mismatch')
    selected=[r for r in summary['results'] if r['finalist']==finalist_id]
    if len(selected)!=1:raise ValueError('Missing/duplicate aggregate finalist')
    row=selected[0]
    if sorted((m['id'],m['seed']) for m in row['members'])!=sorted((r['id'],r['seed']) for r in matching):raise ValueError('Aggregate member identity mismatch')
    if row['export_eligible'] is not True or not np.isfinite(row['mean_delta']) or row['mean_delta']<=0:raise ValueError('Preregistered mean-prediction confirmation eligibility rule not met')
    return row

def contract(finalist_id):
    if sha(FINALISTS)!=FINALISTS_SHA:raise ValueError('Finalist declaration differs from preregistered SHA')
    frozen=read(FINALISTS);protocol=read(RUN/'PROTOCOL.json')
    if frozen['source_version']!=SOURCE_VERSION:raise ValueError('Unexpected source version')
    found=[f for f in frozen['finalists'] if f['id']==finalist_id]
    if len(found)!=1 or not finalist_id.replace('_','').isalnum():raise ValueError('Unknown/invalid finalist ID')
    f=found[0]
    if fingerprint(f['recipe'])!=f['recipe_fingerprint']:raise ValueError('Recipe fingerprint mismatch')
    if frozen['deployment_seeds']!=[260929,260930]:raise ValueError('Deployment seed list changed')
    if not frozen['development_search_closed']:raise ValueError('Development must be closed')
    pointer=REPO/'CURRENT_BEST.json'
    if sha(pointer)!=frozen['official_pointer_sha256'] or sha(pointer)!=protocol['champion_pointer_sha256']:raise ValueError('Official champion pointer changed')
    manifest=RUN/'source_versions'/SOURCE_VERSION/'HASHES.json';sources=read(manifest)
    if fingerprint(sources)[:16]!=SOURCE_VERSION:raise ValueError('Source manifest identity mismatch')
    watched={str(REPO/p):v for p,v in sources.items()}
    watched.update({str(FINALISTS):FINALISTS_SHA,str(pointer):sha(pointer),str(RUN/'PROTOCOL.json'):sha(RUN/'PROTOCOL.json'),
                    str(manifest):sha(manifest),str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    for name in ('train_samples.csv','train_features.csv','test_samples.csv','test_features.csv'):
        path=DATA/name;digest=sha(path)
        if name.startswith('train_') and digest!=protocol['data_hashes'][name]:raise ValueError('Training data hash mismatch')
        watched[str(path)]=digest
    verify_hashes(watched)
    # Existing summary records only: no confirmation arrays or label rows loaded.
    matching=[]
    for path in (RUN/'jobs').glob('confirmation_*/result.json'):
        r=read(path)
        if fingerprint(r['recipe'])==f['recipe_fingerprint']:
            if r['status']!='completed' or r['phase']!='confirmation' or r['source_version']!=SOURCE_VERSION or r['source_hashes']!=sources:
                raise ValueError('Confirmation integrity failure')
            matching.append(r);watched[str(path)]=sha(path)
    if sorted(r['seed'] for r in matching)!=frozen['confirmation_seeds']:raise ValueError('Missing/duplicate frozen confirmation seeds')
    aggregate_path=RUN/'reviews/confirmation_aggregate.json'
    aggregate=validate_aggregate(read(aggregate_path),finalist_id,matching);watched[str(aggregate_path)]=sha(aggregate_path)
    import complementarity
    if complementarity.validate_recipe(f['recipe'])!=f['recipe']:raise ValueError('Recipe normalization drift')
    return dict(finalist=f,seeds=frozen['deployment_seeds'],watched_hashes=watched,
                finalists_sha256=FINALISTS_SHA,source_version=SOURCE_VERSION,
                confirmation_seed_deltas={str(r['seed']):r['outcome']['delta_score'] for r in matching},
                confirmation_mean_prediction_delta=aggregate['mean_delta'],
                eligibility='predeclared arithmetic-mean prediction confirmation delta positive; historically reused set, not pristine',
                official_score=None,model_weights_saved=False)

def load_data():
    frozen=DATA.parent
    if str(frozen) not in sys.path:sys.path.insert(0,str(frozen))
    import core
    if Path(core.__file__).resolve()!=frozen/'core.py':raise ValueError('Wrong core module origin')
    # Require test tables to contain only the documented inference inputs.
    import pandas as pd
    samples=pd.read_csv(DATA/'test_samples.csv',dtype={'sample_id':str})
    features=pd.read_csv(DATA/'test_features.csv',dtype={'sample_id':str})
    if list(samples.columns)!=['sample_id','spout_no'] or set(features.columns)!=set(['sample_id']+[v for v in core.ALL_FEATURES if v!='spout_no']):raise ValueError('Unexpected test columns / possible target columns')
    train=core.read_train(DATA);test=core.merge_data(samples,features)
    if len(train)!=N_TRAIN or len(test)!=N_TEST:raise ValueError('Unexpected competition split row count')
    x=train[core.ALL_FEATURES].to_numpy(float);y=train[['tap_iron','tap_time_len']].to_numpy(float);xe=test[core.ALL_FEATURES].to_numpy(float)
    ids=test.sample_id.astype(str).to_numpy()
    if not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():raise ValueError('Invalid features/targets')
    validate_prediction(ids,np.ones((len(ids),2)))
    return x,y,xe,ids,list(core.ALL_FEATURES)

def validate_prediction(ids,pred):
    ids=list(map(str,ids));pred=np.asarray(pred,float)
    if len(ids)!=N_TEST or len(set(ids))!=N_TEST or any(not v.strip() for v in ids):raise ValueError('Expected 322 unique nonempty IDs')
    if pred.shape!=(N_TEST,2) or not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Predictions must be finite positive 322x2')

def split_metadata(meta):
    arrays={};json_meta={}
    def clean(value):
        if isinstance(value,np.ndarray):raise ValueError('Nested ndarray is forbidden in JSON metadata')
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [clean(v) for v in value]
        if isinstance(value,np.generic):return value.item()
        return value
    for key,value in meta.items():
        if isinstance(value,np.ndarray):arrays['learner_'+key]=value
        else:json_meta[key]=clean(value)
    json.dumps(json_meta,allow_nan=False)
    return json_meta,arrays

def peak_rss():
    import psutil
    memory=psutil.Process().memory_info();return int(getattr(memory,'peak_wset',memory.rss))

def verify_done(directory,expected_contract,expected_seed):
    done=read(directory/'DONE.json');meta=read(directory/'metadata.json')
    if done['prediction_sha256']!=sha(directory/'prediction.npz') or done['metadata_sha256']!=sha(directory/'metadata.json'):raise ValueError('Completed export artifacts changed')
    if meta['contract']!=expected_contract or meta['status']!='completed':raise ValueError('Completed export contract mismatch')
    if meta['seed']!=expected_seed or int(directory.name)!=expected_seed or meta['finalist']!=expected_contract['finalist']['id']:raise ValueError('Completed export seed/finalist identity mismatch')
    return meta

def worker(finalist_id,seed):
    if not isinstance(finalist_id,str) or not finalist_id.isascii() or not finalist_id.replace('_','').isalnum() or isinstance(seed,bool) or not isinstance(seed,int):raise ValueError('Unsafe finalist/seed output identity')
    directory=HERE/'runs'/finalist_id/str(seed)
    # A competing process fails the lock before changing any shared task status.
    with process_lock(directory/'process.lock'):
        start=time.perf_counter()
        try:
            locked=contract(finalist_id)
            if seed not in locked['seeds']:raise ValueError('Seed not in frozen deployment list')
            if (directory/'DONE.json').exists():
                meta=verify_done(directory,locked,seed)
                terminal=dict(status='completed',reused=True,finalist=finalist_id,seed=seed,path=str(directory),peak_rss_bytes=meta['peak_rss_bytes'],completed_at=meta['completed_at'])
                write(directory/'status.json',terminal)
                return terminal
            write(directory/'status.json',dict(status='running',pid=os.getpid(),started_at=now(),finalist=finalist_id,seed=seed,peak_rss_bytes=peak_rss()))
            x,y,xe,ids,names=load_data();verify_hashes(locked['watched_hashes'])
            import complementarity
            pred,learner=complementarity.fit_predict(locked['finalist']['recipe'],x,y,xe,seed=seed,feature_names=names)
            validate_prediction(ids,pred);json_meta,arrays=split_metadata(learner)
            verify_hashes(locked['watched_hashes'])
            np.savez_compressed(directory/'prediction.npz',sample_id=ids.astype(str),pred=pred,**arrays)
            metadata=dict(status='completed',finalist=finalist_id,seed=seed,contract=locked,learner=json_meta,
                          train_rows=len(x),test_rows=len(xe),test_labels_used=False,confirmation_feedback_used_for_fit_or_tuning=False,
                          full_official_training_includes_previous_confirmation_rows=True,
                          peak_rss_bytes=peak_rss(),seconds=time.perf_counter()-start,completed_at=now(),
                          official_score=None,model_weights_saved=False,
                          reproducibility='Frozen source, recipe, data and seeds allow full retraining; trained weights not saved; independent cold-retrain byte equality not claimed.')
            write(directory/'metadata.json',metadata);verify_hashes(locked['watched_hashes'])
            done=dict(status='completed',prediction_sha256=sha(directory/'prediction.npz'),metadata_sha256=sha(directory/'metadata.json'))
            write(directory/'DONE.json',done)
            terminal=dict(status='completed',finalist=finalist_id,seed=seed,peak_rss_bytes=metadata['peak_rss_bytes'],seconds=metadata['seconds'],completed_at=metadata['completed_at'],prediction_sha256=done['prediction_sha256'])
            write(directory/'status.json',terminal);return terminal
        except Exception:
            error=dict(status='failed',finalist=finalist_id,seed=seed,error=traceback.format_exc(),peak_rss_bytes=peak_rss(),seconds=time.perf_counter()-start,failed_at=now())
            write(directory/'ERROR.json',error);write(directory/'status.json',error);raise

def csv_bytes(ids,pred):
    validate_prediction(ids,pred);out=io.StringIO(newline='');writer=csv.writer(out,lineterminator='\n');writer.writerow(COLS)
    for ident,row in zip(ids,pred):writer.writerow([str(ident),f'{row[0]:.10f}',f'{row[1]:.10f}'])
    return out.getvalue().encode('utf8')

def verify_zip(path,ids,expected_csv):
    with zipfile.ZipFile(path) as archive:
        if archive.namelist()!=['result.csv'] or archive.testzip() is not None:raise ValueError('ZIP must contain exactly root result.csv')
        payload=archive.read('result.csv')
    if payload!=expected_csv:raise ValueError('ZIP payload differs from result.csv')
    reader=csv.DictReader(io.StringIO(payload.decode('utf8')))
    if reader.fieldnames!=COLS:raise ValueError('CSV column mismatch')
    rows=list(reader);actual_ids=[row['sample_id'] for row in rows]
    pred=np.array([[float(row[k]) for k in COLS[1:]] for row in rows])
    validate_prediction(actual_ids,pred)
    if actual_ids!=list(map(str,ids)):raise ValueError('Test sample order mismatch')
    for row in rows:
        for key in COLS[1:]:
            if len(row[key].split('.')[-1])!=10 or 'e' in row[key].lower():raise ValueError('Expected ten fixed decimal places')
    return dict(rows=len(rows),csv_sha256=hashlib.sha256(payload).hexdigest(),zip_sha256=sha(path),zip_members=['result.csv'])

def assemble(finalist_id):
    locked=contract(finalist_id);directory=HERE/'submissions'/finalist_id
    with process_lock(HERE/'submissions'/f'{finalist_id}.lock'):
        # Read only official inference ID order here, never targets or confirmation rows.
        with (DATA/'test_samples.csv').open(encoding='utf-8-sig',newline='') as stream:ids=[r['sample_id'] for r in csv.DictReader(stream)]
        predictions=[];members=[]
        for seed in locked['seeds']:
            source=HERE/'runs'/finalist_id/str(seed);metadata=verify_done(source,locked,seed)
            with np.load(source/'prediction.npz',allow_pickle=False) as data:
                if data['sample_id'].tolist()!=ids:raise ValueError('Worker prediction IDs/order differ from test_samples')
                pred=data['pred'];validate_prediction(ids,pred);predictions.append(pred)
            members.append(dict(seed=seed,prediction_sha256=sha(source/'prediction.npz'),metadata_sha256=sha(source/'metadata.json')))
        pred=np.mean(np.stack(predictions),axis=0);payload=csv_bytes(ids,pred);verify_hashes(locked['watched_hashes'])
        if directory.exists():
            if not (directory/'EXPORT.json').exists():raise FileExistsError('Incomplete existing submission directory; preserve for inspection')
            previous=read(directory/'EXPORT.json')
            if previous['contract']!=locked or previous['members']!=members:raise ValueError('Submission identity changed')
            verified=verify_zip(directory/previous['zip_name'],ids,payload)
            if (directory/'result.csv').read_bytes()!=payload:raise ValueError('Existing CSV changed')
            return dict(status='completed',reused=True,**verified,path=str(directory))
        directory.mkdir(parents=True)
        zip_name=f'求放过_Night_{finalist_id}_322_submission.zip'
        (directory/'result.csv').write_bytes(payload)
        info=zipfile.ZipInfo('result.csv',(2026,9,27,8,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=2175008768
        with zipfile.ZipFile(directory/zip_name,'w') as archive:archive.writestr(info,payload,compresslevel=6)
        verified=verify_zip(directory/zip_name,ids,payload);verify_hashes(locked['watched_hashes'])
        report=dict(status='completed',finalist=finalist_id,contract=locked,members=members,aggregation='arithmetic mean of both preregistered complete pipeline predictions',
                    zip_name=zip_name,**verified,exported_at=now(),official_score=None,model_weights_saved=False,
                    test_labels_used=False,confirmation_feedback_used_for_fit_or_tuning=False,
                    full_official_training_includes_previous_confirmation_rows=True,automatic_competition_upload=False,
                    reproducibility='Exact submitted bytes preserved; source/recipe retraining supported, weights not saved, independent cold-retrain equality not yet tested.')
        write(directory/'EXPORT.json',report);return dict(status='completed',path=str(directory),zip_name=zip_name,**verified)

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('worker');p.add_argument('--finalist',required=True);p.add_argument('--seed',required=True,type=int)
    p=sub.add_parser('assemble');p.add_argument('--finalist',required=True)
    args=parser.parse_args()
    result=worker(args.finalist,args.seed) if args.command=='worker' else assemble(args.finalist)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
