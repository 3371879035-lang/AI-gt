"""Nested selection, frozen-epoch outer refit, matched local parent comparison."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

MODEL_FILES={'joint_pc':'joint_pc.py','conditional_density':'density_models.py',
    'factor_pc':'factor_pc.py','tensor_interaction':'tensor_models.py',
    'teacher_energy':'teacher_energy.py','reliable_energy':'reliable_energy.py','rational':'rational_models.py',
    'frozen_energy':'frozen_energy.py','orthogonal_residual':'orthogonal_residual.py','kernel_residual':'kernel_residual.py',
    'denoised_anchor_pc':'denoised_anchor_pc.py','joint_factor_residual':'joint_factor_residual.py',
    'center_scale_residual':'center_scale_residual.py','crossfit_sensitivity':'crossfit_sensitivity.py',
    'direct_spline_factors':'direct_spline_factors.py','joint_density_coding':'joint_density_coding.py',
    'unrolled_target_pc':'unrolled_target_pc.py','ordinal_residual_distribution':'ordinal_residual_distribution.py',
    'expert_target_pc':'expert_target_pc.py','warm_channel_coupling':'warm_channel_coupling.py',
    'functional_mixture_lad':'functional_mixture_lad.py','trajectory_energy_pc':'trajectory_energy_pc.py',
    'warm_tangent_lad':'warm_tangent_lad.py'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum())}
def check_time(root):
    settings=json.loads((root/'SETTINGS.json').read_text('utf-8'))
    if (root/'STOP').exists() or (datetime.now(timezone.utc)>=datetime.fromisoformat(settings['stop_at']) and not settings.get('finish_active_after_checkpoint',False)):raise RuntimeError('Authorized deadline reached')

def feature_inputs(fold,x,names,a,b,tr,va):
    if 'feature_path' not in fold:return x[a],x[b],x[tr],x[va],names
    fp=Path(fold['feature_path']);mp=Path(fold['feature_metadata_path'])
    if sha(fp)!=fold['feature_hash'] or sha(mp)!=fold['feature_metadata_hash']:raise ValueError('Frozen functional features changed')
    metadata=json.loads(mp.read_text('utf-8'))
    if metadata['feature_sha256']!=sha(fp) or metadata['parent_prediction_sha256']!=fold['parent_hash'] or metadata['parent_recipe_hash']!=fold['parent_recipe_hash']:raise ValueError('Functional feature parent differs')
    with np.load(fp,allow_pickle=False) as f:
        for key,rows in [('selection_train_idx',a),('selection_valid_idx',b),('train_idx',tr),('valid_idx',va)]:
            if not np.array_equal(f[key],rows):raise ValueError('Functional feature row order differs')
        extra=[f[k].copy() for k in ('selection_train_oof','selection_valid','outer_train_oof','outer_valid')]
        added=f['names'].tolist()
    if len(added)!=20 or len(set(names+added))!=len(names)+20:raise ValueError('Functional feature identities differ')
    for features,rows in zip(extra,(a,b,tr,va)):
        if features.shape!=(len(rows),20) or not np.isfinite(features).all():raise ValueError('Invalid function features')
    return *(np.column_stack([x[rows],features]) for rows,features in zip((a,b,tr,va),extra)),names+added

def stage_config(job,fold,stage,fit,query):
    config=dict(job['config'])
    if config['family'] not in ('warm_channel_coupling','warm_tangent_lad'):return config
    path=Path(fold['warm_manifest_path'])
    if sha(path)!=fold['warm_manifest_sha256']:raise ValueError('Warm manifest changed')
    entry=json.loads(path.read_text('utf-8'))[stage]
    weight=Path(entry['checkpoint_path']);meta=Path(entry['metadata_path'])
    root=Path(job['root']).resolve()
    if not weight.resolve().is_relative_to(root) or not meta.resolve().is_relative_to(root):raise ValueError('Warm initialization outside isolation')
    if sha(weight)!=entry['checkpoint_sha256'] or sha(meta)!=entry['metadata_sha256']:raise ValueError('Warm initialization changed')
    provenance=json.loads(meta.read_text('utf-8'))
    if not np.array_equal(provenance['fit_idx'],fit) or np.intersect1d(provenance['fit_idx'],query).size:raise ValueError('Warm initialization contains query or wrong fit')
    if provenance.get('evaluation_labels_used') is not False:raise ValueError('Warm initialization label scope unknown')
    source_key='parent_engine/w07/source/distribution.py'
    if provenance['source_sha256']!=job['source_files'][source_key]:raise ValueError('Warm original source differs')
    config.update(warm_checkpoint_path=str(weight),warm_checkpoint_sha256=sha(weight),
        warm_source_path=str(Path(job['source_dir'])/source_key),warm_source_sha256=job['source_files'][source_key])
    return config

def bind_prepared_fold(job,fold,artifact):
    if 'pending_parent_preparation' not in fold:return fold
    root=Path(job['root']);dependency=fold['pending_parent_preparation']
    if dependency!=job.get('parent_preparation_job') or Path(dependency).name!=dependency:raise ValueError('Wrong deferred dependency')
    donepath=root/'artifacts'/dependency/'DONE.json';done=json.loads(donepath.read_text('utf-8'))
    if done.get('status')!='completed' or not done.get('historical_confirmation_preparation_only'):raise ValueError('Preparation not completed')
    pp=root/'data/parents_w07'/fold['id']/'predictions.npz';mp=pp.with_name('metadata.json');meta=json.loads(mp.read_text('utf-8'))
    if sha(pp)!=done['prediction_sha256'] or sha(pp)!=meta['prediction_sha256'] or meta['parent_recipe_hash']!=fold['parent_recipe_hash']:raise ValueError('Prepared parent identity differs')
    if meta['contract']['dataset_sha256']!=job['dataset_hash'] or meta['contract']['protocol_sha256']!=job['protocol_hash']:raise ValueError('Prepared data identity differs')
    with np.load(pp,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    import nested_w07_worker
    audit=nested_w07_worker.validate_trace(meta,arrays)
    contract=json.loads((root/'data/protocol.json').read_text('utf-8'))['splits'][fold['id']]
    if contract['role']!='confirmation':raise ValueError('Expected frozen historical confirmation')
    if not np.array_equal(arrays['train_idx'],contract['train']) or not np.array_equal(arrays['valid_idx'],contract['valid']):raise ValueError('Prepared partition differs from frozen protocol')
    entries={}
    for trace in meta['fit_trace']:
        stage={'selection_valid':'selection','outer_valid':'refit'}.get(trace['stage'])
        if not stage:continue
        member=next(m for m in trace['detail']['outer_fit']['members'] if m.get('job',{}).get('id')=='pool_base_260975')
        directory=root/'cache/w07_members'/member['identity'][:24];weight=directory/'weights.pt';m=directory/'MODEL.json'
        if sha(weight)!=member['weights_sha256']:raise ValueError('Prepared expert weights differ')
        entries[stage]=dict(checkpoint_path=str(weight),checkpoint_sha256=sha(weight),metadata_path=str(m),metadata_sha256=sha(m))
    if set(entries)!={'selection','refit'}:raise ValueError('Incomplete initial experts')
    manifest=artifact/(fold['id']+'_warm_manifest.json');save(manifest,entries)
    bound={**fold,'parent_path':str(pp),'parent_hash':sha(pp),'metadata_path':str(mp),'metadata_hash':sha(mp),'warm_manifest_path':str(manifest),'warm_manifest_sha256':sha(manifest)}
    save(artifact/(fold['id']+'_INPUT_BINDINGS.json'),dict(bound_fold=bound,preparation_done_sha256=sha(donepath),audit=audit,bound_before_learning=True,query_labels_used=False))
    return bound
def run(path):
    job=json.loads(Path(path).read_text('utf-8'));root=Path(job['root']);source=Path(job['source_dir']);start=time.monotonic()
    if sha(root/'data/dataset.npz')!=job['dataset_hash'] or sha(root/'data/protocol.json')!=job['protocol_hash']:raise ValueError('Frozen training data changed')
    for name,h in job['source_files'].items():
        if sha(source/name)!=h:raise ValueError('Frozen source changed')
    if job.get('kind')=='teacher_features_build':
        filename='capacity_matched_features.py' if job['config'].get('capacity_matching') else 'expert_contrast_features.py'
        spec=importlib.util.spec_from_file_location('steel2_expert_features',source/filename)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.run(path);return
    if job.get('kind') in ('nested_parent_build','matched_confirmation_preparation'):
        spec=importlib.util.spec_from_file_location('steel2_nested_parent_worker',source/'nested_w07_worker.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.run(path);return
    if job.get('kind')=='baseline':
        spec=importlib.util.spec_from_file_location('night_baseline',source/'baseline_worker.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.run(path);return
    filename=MODEL_FILES[job['config']['family']]
    spec=importlib.util.spec_from_file_location('night_model',source/filename);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    with np.load(root/'data/dataset.npz',allow_pickle=False) as data:x,y,names=data['X'].astype(float),data['y'].astype(float),data['names'].tolist()
    artifact=root/'artifacts'/job['job_id'];artifact.mkdir(parents=True,exist_ok=True);rows=[]
    for fold in job['folds']:
        fold=bind_prepared_fold(job,fold,artifact)
        check_time(root);tick=time.monotonic();pp=Path(fold['parent_path']);mp=Path(fold['metadata_path'])
        if sha(pp)!=fold['parent_hash'] or sha(mp)!=fold['metadata_hash']:raise ValueError('Frozen local parent changed')
        m=json.loads(mp.read_text('utf-8'))
        if m['parent_recipe_hash']!=job['parent_recipe_hash'] or m['prediction_sha256']!=sha(pp):raise ValueError('Wrong local parent lineage')
        with np.load(pp,allow_pickle=False) as z:
            a,b,tr,va=[z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
            pa,pb,pt,pv=[z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')]
        if np.intersect1d(a,b).size or np.intersect1d(tr,va).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Training/selection/query overlap')
        xa,xb,xt,xv,model_names=feature_inputs(fold,x,names,a,b,tr,va)
        cb=lambda:check_time(root)
        selection_config=stage_config(job,fold,'selection',a,b)
        refit_config=stage_config(job,fold,'refit',tr,va)
        selected=mod.fit_predict(selection_config,xa,y[a],pa,xb,pb,model_names,job['seed'],selection_y=y[b],callback=cb)
        fixed=selected['selected_settings']
        # No outer-query targets are passed to refitting or prediction.
        final=mod.fit_predict(refit_config,xt,y[tr],pt,xv,pv,model_names,job['seed'],selected_settings=fixed,callback=cb)
        pred=final['prediction'];trainpred=final['train_prediction'];selpred=selected['prediction']
        if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Nonpositive/nonfinite candidate')
        modelpath=artifact/f"{fold['id']}_model.pt";final['model'].save(modelpath)
        restored=final['model'].__class__.load(modelpath)
        if not np.array_equal(restored.predict(xv,pv),pred):raise ValueError('Saved learned model does not reproduce predictions')
        cp=artifact/f"{fold['id']}_curves.json";save(cp,{'selection':selected['curves'],'refit':final['curves'],'selected_settings':fixed,'outer_labels_used_for_selection':False})
        npz=artifact/f"{fold['id']}_predictions.npz";np.savez_compressed(npz,valid_idx=va,pred=pred,truth=y[va],parent=pv)
        ablation={}
        if hasattr(final['model'],'predict_with_steps'):
            for k in (0,1,3):
                ap,energy=final['model'].predict_with_steps(xv,pv,steps=k,diagnostics=True)
                ablation[str(k)]={'metrics':metric(y[va],ap),'energy_trajectory':energy,'mean_abs_movement_vs_k0':None}
            k0=final['model'].predict_with_steps(xv,pv,steps=0)
            for k in (0,1,3):ablation[str(k)]['mean_abs_movement_vs_k0']=np.abs(final['model'].predict_with_steps(xv,pv,steps=k)-k0).mean(0).tolist()
        test,par=metric(y[va],pred),metric(y[va],pv)
        weights=np.asarray(job['config'].get('task_weights',[1,1]),float)
        def objective(full):return float((np.array([full['wmape_iron'],full['wmape_time']])*weights).sum()/weights.sum())
        train_full,select_full=metric(y[tr],trainpred),metric(y[b],selpred)
        row={k:job.get(k) for k in ('experiment_id','parent_id','family','mechanism_id','mechanism_parent_experiment','hypothesis','structural_edit','source_hash','protocol_hash','parent_recipe_hash','seed','recipe_hash','claims_scope','observed_history_ids','experiment_order','external_evidence_refs','tags','component_edits','estimated_cost_seconds')}
        row.update(job_id=job['job_id'],split=fold['id'],status='completed',protocol_valid=True,expected_splits=[f['id'] for f in job['folds']],
            metrics={'metric_name':'wmape_time' if weights[0]==0 else 'wmape_mean','direction':'lower','unit':'fraction','train':objective(train_full),
                'select':objective(select_full),'test':objective(test),'parent_test':objective(par),
                'train_full':train_full,'select_full':select_full,'test_full':test,'parent_full':par,
                'score_delta_vs_same_local_parent':test['score']-par['score']},
            selected_settings=fixed,selected_epochs=fixed['epochs'],
            selected_iterations=int(final.get('selected_iterations',sum(fixed.get(k,0) for k in ('distill_epochs','energy_epochs','epochs')))),
            curves_path=str(cp),prediction_hash=sha(npz),predictions_path=str(npz),model_path=str(modelpath),
            same_weights_step_ablation=ablation,compute_cost={'wall_seconds':time.monotonic()-tick},created_at=job['created_at'],finished_at=datetime.now(timezone.utc).isoformat(),
            task_weights=weights.tolist(),local_only=True,outer_labels_used_for_selection=False,official_scores_used_for_fitting=False,historical_development_partitions_reused=True,
            feature_bundle_sha256=fold.get('feature_hash'),feature_metadata_sha256=fold.get('feature_metadata_hash'),
            warm_manifest_sha256=fold.get('warm_manifest_sha256'),warm_fit_query_disjoint=True if 'warm_manifest_path' in fold else None)
        save(root/'results'/f"{job['job_id']}__{fold['id']}.json",row);rows.append(row)
        print(json.dumps({'job':job['job_id'],'fold':fold['id'],'selected_settings':fixed,'delta':test['score']-par['score']},ensure_ascii=False),flush=True)
    save(artifact/'DONE.json',{'job_id':job['job_id'],'status':'completed','folds':[r['split'] for r in rows],'wall_seconds':time.monotonic()-start})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
