"""FIT-only teachers and exact-source C063 adaptation; no metric truth file."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,time,traceback
import numpy as np
import torch
from common import read,save,sha,module,verify_sources,identity,offline
torch.set_num_threads(1)

def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))

def member_prediction(checkpoint,x,names,dist):
    p=dist.validate_recipe(checkpoint['recipe']);columns=p['input_features']
    net=dist._model(len(columns),np.ones((2,2)),checkpoint['cols'],p,checkpoint['seed'])
    net.load_state_dict(checkpoint['state_dict']);net.eval()
    arr=(x[:,[names.index(n) for n in columns]]-np.asarray(checkpoint['center']))/np.asarray(checkpoint['scale'])
    with torch.no_grad():out=np.concatenate([net(torch.tensor(arr[i:i+p['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(arr),p['batch_size'])])
    return out[:,0,1] if out.ndim==3 else out[:,0]

def teacher(job,session,out):
    context=job['context'];z=np.load(context,allow_pickle=False)
    if sha(context)!=job['context_sha256']:raise ValueError('Teacher data changed')
    if any(k in z.files for k in ('query_y','selection_y','outer_y')):raise ValueError('Teacher query labels physically forbidden')
    if set(z['fit_ids'].tolist()) & set(z['query_ids'].tolist()):raise ValueError('FIT/query teacher overlap')
    dist=module('_c063_W07_distribution',Path(session['snapshot'])/'distribution.py')
    source_hash=session['sources']['distribution.py'];recipe=job['member_job'];start=time.monotonic()
    if job.get('reuse_weights'):
        if sha(job['reuse_weights'])!=job['reuse_weights_sha256']:raise ValueError('Reused member changed')
        c=torch.load(job['reuse_weights'],map_location='cpu',weights_only=True);new=False;detail={}
    else:
        _,detail=dist.fit_predict(recipe['recipe'],z['fit_x'],z['fit_y'],z['fit_x'][:4],seed=recipe['seed'],feature_names=z['names'].tolist())
        c=dist.EXPORTED_CHECKPOINT;torch.save(c,out/'weights.pt');new=True
    weight=out/'weights.pt' if new else Path(job['reuse_weights'])
    pred=member_prediction(c,z['query_x'],z['names'].tolist(),dist)
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid W07 teacher')
    np.savez_compressed(out/'prediction.npz',query_ids=z['query_ids'],prediction=pred)
    meta=dict(identity=job['member_identity'],fit_idx=z['fit_idx'].tolist(),job=recipe,source_sha256=source_hash,
        weights_sha256=sha(weight),epochs=int(detail.get('selected_epochs',c.get('selected_epochs',0))),
        epoch_selection='own supplied FIT internal selection then fresh FIT refit',evaluation_labels_used=False,
        inner_train_global_idx=z['fit_idx'][detail['inner_train_indices']].tolist() if new else [],
        inner_stop_global_idx=z['fit_idx'][detail['inner_stop_indices']].tolist() if new else [],runtime_seconds=time.monotonic()-start)
    save(out/'MODEL.json',meta)
    return dict(job_id=job['id'],kind='teacher',member_identity=job['member_identity'],weights_path=str(weight),
        weights_sha256=sha(weight),metadata_path=str(out/'MODEL.json'),metadata_sha256=sha(out/'MODEL.json'),
        prediction_path=str(out/'prediction.npz'),prediction_sha256=sha(out/'prediction.npz'),new_training=new)

def head(job,session,out):
    p=Path(job['context']);z=np.load(p,allow_pickle=False)
    if sha(p)!=job['context_sha256']:raise ValueError('Head context changed')
    if set(z['fit_ids'].tolist()) & set(z['query_ids'].tolist()):raise ValueError('Head FIT/query overlap')
    fixed=job.get('selected_settings')
    if job['stage']=='outer' and (fixed is None or 'selection_y' in z.files):raise ValueError('Outer head must be blind and frozen')
    if job['stage']=='inner' and (fixed is not None or 'selection_y' not in z.files):raise ValueError('Inner selection missing')
    weight=Path(job['warm_checkpoint']);mp=Path(job['warm_metadata'])
    if sha(weight)!=job['warm_checkpoint_sha256'] or sha(mp)!=job['warm_metadata_sha256']:raise ValueError('Warm binding changed')
    wm=read(mp)
    if not np.array_equal(wm['fit_idx'],z['fit_idx']) or wm['source_sha256']!=session['sources']['distribution.py'] or wm['evaluation_labels_used'] is not False:raise ValueError('Warm FIT/source/label roles differ')
    cfg=dict(coupling='bilinear',readout='direct',max_epochs=120,member_coefficient=.5*.3/7+.5/16,
        warm_checkpoint_path=str(weight),warm_checkpoint_sha256=sha(weight),
        warm_source_path=str(Path(session['snapshot'])/'distribution.py'),warm_source_sha256=session['sources']['distribution.py'])
    modelmod=module('_c063_omitted_unused_FIT_diagnostic',Path(session['snapshot'])/'warm_channel_coupling_adapter.py')
    result=modelmod.fit_predict(cfg,z['fit_x'],z['fit_y'],None,z['query_x'],z['query_parent'],z['names'].tolist(),261001,
        selection_y=z['selection_y'] if job['stage']=='inner' else None,selected_settings=fixed)
    modelpath=out/'model.joblib';result['model'].save(modelpath)
    restored=modelmod.WarmChannelCoupling.load(modelpath);pred=result['prediction']
    if not np.array_equal(pred,restored.predict(z['query_x'],z['query_parent'])):raise ValueError('Saved inference differs')
    if not np.array_equal(pred[:,0],z['query_parent'][:,0]):raise ValueError('C063 changed Iron')
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid C063 predictions')
    np.savez_compressed(out/'prediction.npz',query_ids=z['query_ids'],prediction=pred,parent=z['query_parent'])
    save(out/'CURVES.json',result['curves'])
    record=dict(job_id=job['id'],kind='head',stage=job['stage'],fold=job['fold'],seed=261001,
        selected_settings=result['selected_settings'],selected_iterations=result['selected_iterations'],
        model_path=str(modelpath),model_sha256=sha(modelpath),prediction_path=str(out/'prediction.npz'),
        prediction_sha256=sha(out/'prediction.npz'),curves_path=str(out/'CURVES.json'),curves_sha256=sha(out/'CURVES.json'),
        same_FIT_warm_member_index=6,member_seed=260975,full_nested_858_protocol=False,unused_FIT_parent_diagnostics_omitted=True)
    if job['stage']=='inner':record.update(inner_metric=metric(z['selection_y'],pred),parent_inner_metric=metric(z['selection_y'],z['query_parent']))
    return record

def run(jobpath):
    offline();job=read(jobpath);session=read(job['session']);verify_sources(session)
    out=Path(job['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists():raise ValueError('Completed job must not be retrained')
    save(out/'WORKER.json',identity());tick=time.monotonic()
    try:
        result=teacher(job,session,out) if job['kind']=='teacher' else head(job,session,out)
        result.update(status='completed',job_sha256=sha(jobpath),source_hashes=session['sources'],elapsed_seconds=time.monotonic()-tick)
        save(out/'RESULT.json',result)
    except Exception:
        save(out/'FAILED.json',dict(job_id=job['id'],traceback=traceback.format_exc()));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);a=parser.parse_args();run(a.job)
