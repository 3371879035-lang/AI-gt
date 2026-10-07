"""User-authorized exploratory submission; frozen recipe despite lower confirmation.

Reuses the verified all-training MDV2 prediction cache; fits two new experts.
Never calls the official platform. Does not claim saved weights or a new score.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,importlib.util,zipfile,shutil,csv,io
import numpy as np
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
WORK=HERE.parent
DATA=WORK/'v20y_final_20260926/data'
NIGHT=WORK/'overnight_dream_20260927'
MODEL=WORK/'structural_dream_20260927_r04_confirm/neural.py'
BASE=NIGHT/'delivery/runs/sparse_half/260929'
SEEDS=[260927,260928]

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
helpers=load('prior_export_helpers',NIGHT/'delivery/export_finalists.py')

def freeze():
    if (HERE/'MANIFEST.json').exists():raise FileExistsError('Already frozen')
    best=read(REPO/'CURRENT_BEST.json');assert best['current_best']['score']==96.5067
    source=read(WORK/'structural_dream_20260927_r04_confirm/runs/confirmation/BATCH.json')
    jobs=read(HERE/'CANDIDATES.json')
    assert [j['seed'] for j in jobs]==SEEDS
    for j in jobs:
        assert j==next(x for x in source['jobs'] if x['id']==j['id'])
        assert sha(MODEL)==j['source_hashes'][MODEL.relative_to(REPO).as_posix()]
    assert jobs[0]['recipe']==jobs[1]['recipe']
    done=read(BASE/'DONE.json');meta=read(BASE/'metadata.json')
    assert sha(BASE/'prediction.npz')==done['prediction_sha256']
    assert sha(BASE/'metadata.json')==done['metadata_sha256']
    assert meta['status']=='completed' and meta['seed']==260929
    assert meta['learner']['recipe']['baseline_seed']==260926
    files=[MODEL,Path(__file__),HERE/'CANDIDATES.json',REPO/'CURRENT_BEST.json',BASE/'prediction.npz',BASE/'metadata.json',BASE/'DONE.json',NIGHT/'delivery/export_finalists.py',DATA.parent/'core.py']
    for name in ('train_samples.csv','train_features.csv','test_samples.csv','test_features.csv'):
        f=DATA/name;assert sha(f)==meta['contract']['watched_hashes'][str(f)];files.append(f)
    champion=REPO/best['current_best']['prediction']
    assert sha(champion)==best['current_best']['result_csv_sha256'];files.append(champion)
    hashes={str(f.relative_to(REPO)):sha(f) for f in files}
    manifest=dict(recipe=jobs[0]['recipe'],seeds=SEEDS,hashes=hashes,champion_csv=str(champion),
        deployment='Iron=unchanged MDV2; Time=0.5 MDV2+0.5 mean(new experts)',
        baseline='Verified saved full-training MDV2 predictions; no baseline refit',
        official_score=None,official_best=96.5067,
        export_authorization='User requested an official trial despite lower local confirmation; no requirement to pass prior candidate eligibility gate',
        development_score=96.29022530197982,historical_confirmation_score=None,
        historical_reference_score=96.49988703589548,model_weights_saved=False)
    write(HERE/'MANIFEST.json',manifest)
    for f in (MODEL,Path(__file__),DATA.parent/'core.py',NIGHT/'delivery/export_finalists.py'):
        dst=HERE/'source_snapshot'/f.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(f.read_bytes())
    return manifest

def verify():
    m=read(HERE/'MANIFEST.json')
    for p,h in m['hashes'].items():
        if sha(REPO/p)!=h:raise ValueError('Changed frozen file: '+p)
    return m

def worker(seed):
    m=verify();assert seed in SEEDS
    out=HERE/'runs'/str(seed);out.mkdir(exist_ok=False)
    x,y,xe,ids,names=helpers.load_data()
    model=load('candidate_model',MODEL)
    pred,meta=model.fit_predict(m['recipe'],x,y,xe,seed=seed,feature_names=names)
    helpers.validate_prediction(ids,pred)
    jm,arrays=helpers.split_metadata(meta)
    np.savez_compressed(out/'prediction.npz',sample_id=ids.astype(str),pred=pred,**arrays)
    write(out/'metadata.json',dict(seed=seed,recipe=m['recipe'],learner=jm,train_rows=len(x),test_rows=len(xe),
        model_weights_saved=False,test_labels_used=False,full_training_includes_historical_confirmation=True,
        manifest_sha256=sha(HERE/'MANIFEST.json')))
    verify()
    write(out/'DONE.json',dict(prediction_sha256=sha(out/'prediction.npz'),metadata_sha256=sha(out/'metadata.json')))
    print(json.dumps(dict(seed=seed,status='completed',post_warmup_epochs=meta['post_warmup_epochs'])),flush=True)

def assemble():
    m=verify()
    with (DATA/'test_samples.csv').open(encoding='utf-8-sig',newline='') as f:ids=[row['sample_id'] for row in csv.DictReader(f)]
    with np.load(BASE/'prediction.npz',allow_pickle=False) as z:
        assert z['sample_id'].tolist()==ids
        baseline=z['learner_teacher_eval_predictions'].copy()
    members=[];arrays=[]
    for seed in SEEDS:
        p=HERE/'runs'/str(seed);done=read(p/'DONE.json');meta=read(p/'metadata.json')
        assert meta['seed']==seed and meta['recipe']==m['recipe'] and meta['manifest_sha256']==sha(HERE/'MANIFEST.json')
        assert sha(p/'prediction.npz')==done['prediction_sha256'] and sha(p/'metadata.json')==done['metadata_sha256']
        with np.load(p/'prediction.npz',allow_pickle=False) as z:
            assert z['sample_id'].tolist()==ids;arrays.append(z['pred'].copy())
        members.append(dict(seed=seed,post_warmup_epochs=meta['learner']['post_warmup_epochs'],**done))
    final=baseline.copy();final[:,1]=.5*baseline[:,1]+.5*np.mean(arrays,axis=0)[:,1]
    payload=helpers.csv_bytes(ids,final)
    champion=list(csv.DictReader(io.StringIO(Path(m['champion_csv']).read_text(encoding='utf-8-sig'))))
    rows=list(csv.DictReader(io.StringIO(payload.decode())))
    assert [r['sample_id'] for r in champion]==ids
    assert [r['pred_tap_iron'] for r in champion]==[r['pred_tap_iron'] for r in rows]
    name='求放过_AugmentedSparseJoint_322_submission.zip';path=HERE/'submission'/name
    if path.exists():raise FileExistsError(path)
    (path.parent/'result.csv').write_bytes(payload)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('result.csv',payload)
    receipt=helpers.verify_zip(path,ids,payload);verify()
    target=Path(r'C:\Users\huani\Downloads')/name
    if target.exists():raise FileExistsError(target)
    shutil.copy2(path,target);assert sha(target)==sha(path)
    old=np.array([float(v['pred_tap_time_len']) for v in champion])
    receipt.update(path=str(target),members=members,official_score=None,official_best=96.5067,
        manifest_sha256=sha(HERE/'MANIFEST.json'),iron_column_unchanged=True,
        time_change_vs_official_best=dict(mean_absolute=float(np.abs(final[:,1]-old).mean()),maximum_absolute=float(np.abs(final[:,1]-old).max())),
        model_weights_saved=False,cold_retrain_byte_identity_verified=False)
    write(HERE/'EXPORT_RECEIPT.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze();print('frozen')
    elif sys.argv[1]=='worker':worker(int(sys.argv[2]))
    elif sys.argv[1]=='assemble':assemble()
    else:raise ValueError('Unknown action')
