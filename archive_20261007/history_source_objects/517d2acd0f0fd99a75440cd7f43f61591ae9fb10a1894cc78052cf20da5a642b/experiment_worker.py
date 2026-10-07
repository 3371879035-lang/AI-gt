"""One frozen structural experiment on one historical matched development fold."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib.util, json, os, time
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.'+str(os.getpid())+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    os.replace(tmp,path)

def metrics(y,p):
    wmape=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(wmape[0]),wmape_time=float(wmape[1]),score=float(100.-50.*wmape.sum()),
                mae=np.abs(y-p).mean(0).tolist())

def learning_calls(module, config, x, y, parents, names, indices, seed, warm_manifest=None, callback=None):
    a,b,tr,va=(indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'))
    pa,pb,pt,pv=(parents[k] for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred'))
    select_config=dict(config);refit_config=dict(config)
    if warm_manifest is not None:
        for stage, cfg, fit, query in [('selection',select_config,a,b),('refit',refit_config,tr,va)]:
            item=warm_manifest[stage]
            if not np.array_equal(item['fit_idx'],fit) or not np.array_equal(item['query_idx'],query):
                raise ValueError('Warm stage does not match supplied partition')
            cfg.update(warm_entries=item['entries'],fit_idx=fit.tolist(),query_idx=query.tolist())
    selected=module.fit_predict(select_config,x[a],y[a],pa,x[b],pb,names,seed,
                                selection_y=y[b],callback=callback)
    settings=selected['selected_settings']
    # Outer-query targets are deliberately NOT passed to refit or prediction.
    final=module.fit_predict(refit_config,x[tr],y[tr],pt,x[va],pv,names,seed,
                             selected_settings=settings,callback=callback)
    return selected,final

def run(path):
    path=Path(path);job=json.loads(path.read_text('utf-8'));root=Path(job['root']);tick=time.monotonic()
    source=Path(job['source_directory'])
    for name,digest in job['source_files'].items():
        if sha(source/name)!=digest:raise ValueError('Frozen source changed')
    if sha(root/'data/dataset.npz')!=job['dataset_sha256'] or sha(root/'data/protocol.json')!=job['protocol_sha256']:
        raise ValueError('Training dataset/protocol changed')
    parent_dir=root/'data/parents_w07'/job['fold']
    if sha(parent_dir/'predictions.npz')!=job['parent_prediction_sha256'] or sha(parent_dir/'metadata.json')!=job['parent_metadata_sha256']:
        raise ValueError('Parent changed')
    meta=json.loads((parent_dir/'metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!=job['parent_recipe_hash'] or meta.get('full_training_weights_used') is not False:
        raise ValueError('Wrong or deployment parent')
    with np.load(root/'data/dataset.npz',allow_pickle=False) as d:
        x,y,names=d['X'].astype(float),d['y'].astype(float),d['names'].tolist()
    with np.load(parent_dir/'predictions.npz',allow_pickle=False) as p:
        indices={k:p[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:p[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=(indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'))
    if np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):
        raise ValueError('Partition overlap')
    warm=None
    if job.get('requires_warm_experts') or job['module']=='joint_experts.py':
        manifest=root/'data/warm_experts'/job['fold']/'manifest.json'
        if sha(manifest)!=job['warm_manifest_sha256']:raise ValueError('Warm manifest changed')
        warm=json.loads(manifest.read_text('utf-8'))
    spec=importlib.util.spec_from_file_location('isolated_structural_model',source/job['module'])
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    output=root/'artifacts'/job['job_id'];output.mkdir(parents=True,exist_ok=True)
    def callback():
        if (root/'STOP').exists():raise RuntimeError('Explicit session stop requested')
    selected,final=learning_calls(mod,job['config'],x,y,parents,names,indices,job['seed'],warm,callback)
    pred=final['prediction'];train=final['train_prediction'];pv=parents['valid_pred']
    if pred.shape!=(len(va),2) or not np.isfinite(pred).all() or (pred<=0).any():
        raise FloatingPointError('Nonpositive/nonfinite structural prediction')
    model_path=output/'model.pt';final['model'].save(model_path)
    loaded=final['model'].__class__.load(model_path)
    if not np.array_equal(loaded.predict(x[va],pv),pred):
        raise ValueError('Save/load prediction differs')
    save(output/'curves.json',dict(selection=selected['curves'],refit=final['curves'],
        selected_settings=selected['selected_settings'],outer_labels_used_for_selection=False))
    np.savez_compressed(output/'predictions.npz',valid_idx=va,pred=pred,parent=pv,truth=y[va])
    ablation={}
    if hasattr(final['model'],'predict_with_steps'):
        for steps in (0,1,3):
            ap,energy=final['model'].predict_with_steps(x[va],pv,steps=steps,diagnostics=True)
            ablation[str(steps)]=dict(metrics=metrics(y[va],ap),energy_trajectory=energy,
                movement_from_deployed_prediction=np.abs(ap-pred).mean(0).tolist(),
                only_diagnostic_not_outer_step_selection=True)
    same_source_controls={}
    if hasattr(final['model'],'predict_control'):
        cpred=final['model'].predict_control(x[va],pv)
        if not np.array_equal(loaded.predict_control(x[va],pv),cpred):
            raise ValueError('Control save/load prediction differs')
        same_source_controls['global_disagreement_route']=dict(
            metrics=metrics(y[va],cpred),train_metrics=metrics(y[tr],final['model'].predict_control(x[tr],parents['train_oof'])),
            selection_metrics=metrics(y[b],selected['model'].predict_control(x[b],parents['selection_valid_pred'])),
            global_control_epochs=final['selected_settings']['global_control_epochs'],
            other_target_exact_parent=bool(np.array_equal(cpred[:,0],pv[:,0])),
            mean_absolute_motion_from_deployed_context=np.abs(cpred-pred).mean(0).tolist(),
            no_outer_control_selection=True,bitwise_control_reload=True)
    parent_metric=metrics(y[va],pv);actual=metrics(y[va],pred)
    result=dict(job_id=job['job_id'],experiment_id=job['experiment_id'],fold=job['fold'],seed=job['seed'],
        status='completed',module=job['module'],config=job['config'],source_hash=job['source_hash'],
        dataset_sha256=job['dataset_sha256'],protocol_sha256=job['protocol_sha256'],parent_recipe_hash=job['parent_recipe_hash'],
        metrics=actual,parent_metrics=parent_metric,score_delta_vs_same_local_parent=actual['score']-parent_metric['score'],
        train_metrics=metrics(y[tr],train),selection_metrics=metrics(y[b],selected['prediction']),
        selected_settings=selected['selected_settings'],same_checkpoint_steps=ablation,
        curves_path=str(output/'curves.json'),model_path=str(model_path),model_sha256=sha(model_path),
        prediction_sha256=sha(output/'predictions.npz'),warm_manifest_sha256=job.get('warm_manifest_sha256'),
        outer_labels_used_for_selection=False,official_scores_used_for_fit_calibration_or_reward=False,
        same_source_controls=same_source_controls,
        local_only=True,reused_historical_development_partition=True,
        seconds=time.monotonic()-tick,finished_at=datetime.now(timezone.utc).isoformat())
    save(root/'results'/(job['job_id']+'.json'),result)
    save(output/'DONE.json',dict(status='completed',job_id=job['job_id'],seconds=result['seconds']))
    print(json.dumps({k:result[k] for k in ('job_id','score_delta_vs_same_local_parent','selected_settings','seconds')},ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(parser.parse_args().job)
