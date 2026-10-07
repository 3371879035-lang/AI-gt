"""Replay fitted, row-excluding teachers as functional contrast features.

This prepares a new representation rather than another scalar residual fit.
Only models already fitted inside each exact nested subset are replayed;
build=False prevents silently fitting a missing or deployment model.
"""
from pathlib import Path
import importlib.util
import time
import numpy as np
import runner
from nested_w07_worker import validate_trace


def assemble(arrays, trace, predictor):
    specification = {'selection_train_oof':('selection_train_idx','selection_train_oof'),
                     'selection_valid':('selection_valid_idx','selection_valid_pred'),
                     'outer_train_oof':('train_idx','train_oof'),
                     'outer_valid':('valid_idx','valid_pred')}
    result = {}; coverage = {}; lookups = {}
    for stage,(idx,pred) in specification.items():
        result[stage] = np.full((len(arrays[idx]),20),np.nan); coverage[stage] = np.zeros(len(arrays[idx]),int)
        lookups[stage] = {int(row):j for j,row in enumerate(arrays[idx])}
    outer_query = set(arrays['valid_idx'].tolist()); selection_train = set(arrays['selection_train_idx'].tolist())
    for record in trace:
        stage = record['stage'].split('/')[0]; fit=np.asarray(record['fit_idx'],int); query=np.asarray(record['eval_idx'],int)
        if stage not in specification: raise ValueError('Unknown nested stage')
        if np.intersect1d(fit,query).size or set(fit)&outer_query: raise ValueError('Functional teacher leakage')
        if stage.startswith('selection') and not set(fit)<=selection_train: raise ValueError('Selection teacher leakage')
        matrix = predictor(fit,query)
        if matrix.shape != (len(query),20) or not np.isfinite(matrix).all(): raise ValueError('Wrong functional representation')
        loc = np.array([lookups[stage][int(row)] for row in query]); result[stage][loc] = matrix; coverage[stage][loc] += 1
    for stage,(_,pred) in specification.items():
        if not np.all(coverage[stage]==1): raise ValueError('Each row requires exactly one excluding functional teacher')
        origin = arrays[pred][:,1,None]
        result[stage] = (result[stage]-origin)/origin
    return result


def run(path):
    started=time.monotonic();job=runner.read(path);root=Path(job['root']);source=Path(job['source_dir'])
    for name,h in job['source_files'].items():
        if runner.sha(source/name)!=h: raise ValueError('Frozen source changed')
        if name=='baseline_protocol.py' or name.startswith('parent_engine/'):
            if runner.sha(root/name)!=h: raise ValueError('Teacher dependency changed')
    fold=job['folds'][0]
    if len(job['folds'])!=1: raise ValueError('One preparation worker per fold')
    if runner.sha(fold['parent_path'])!=fold['parent_hash'] or runner.sha(fold['metadata_path'])!=fold['metadata_hash']: raise ValueError('Teacher bundle changed')
    with np.load(fold['parent_path'],allow_pickle=False) as p: arrays={k:p[k].copy() for k in p.files}
    metadata=runner.read(fold['metadata_path']);audit=validate_trace(metadata,arrays)
    spec=importlib.util.spec_from_file_location('_steel2_contrast_protocol',root/'baseline_protocol.py')
    protocol=importlib.util.module_from_spec(spec);spec.loader.exec_module(protocol)
    import torch
    torch.set_num_threads(1)
    recipe=protocol.w07_recipe();six=[260927,260928,260931,260932,260933,260934];stages=[]
    def check():
        from worker import check_time
        check_time(root)
    def predictor(fit,query):
        check();_,parts,canonical_meta=protocol._t2_parts(fit,query,build=False)
        members=[];member_hashes=[]
        for member in recipe['members']:
            check()
            if 'rebuilt_job' in member:
                pred,meta=protocol._member_predict(recipe['jobs'][member['rebuilt_job']],fit,query,build=False)
                if set(meta['fit_idx'])!=set(fit) or meta['evaluation_labels_used']: raise ValueError('Cached member origin differs')
                member_hashes.append(meta['weights_sha256'])
            else: pred=parts['expert_times'][six.index(member['seed'])]
            members.append(pred)
        stages.append({'fit_rows':len(fit),'query_rows':len(query),'canonical_identity':canonical_meta['identity'],
                       'new_member_model_hashes':member_hashes,'only_cached_fit_local_models_used':True})
        return np.column_stack(members+[parts['actual_baseline_time']])
    features=assemble(arrays,metadata['fit_trace'],predictor);check()
    artifact=root/'artifacts'/job['job_id'];artifact.mkdir(parents=True,exist_ok=True)
    labels=[f"expert_{j:02d}_contrast" for j in range(19)]+['actual_baseline_contrast']
    npz=artifact/'features.npz'
    np.savez_compressed(npz,**features,selection_train_idx=arrays['selection_train_idx'],selection_valid_idx=arrays['selection_valid_idx'],
                        train_idx=arrays['train_idx'],valid_idx=arrays['valid_idx'],names=np.asarray(labels))
    done={'job_id':job['job_id'],'status':'completed','kind':'nested_functional_feature_preparation','fold':fold['id'],
          'feature_path':str(npz),'feature_sha256':runner.sha(npz),'source_hash':job['source_hash'],
          'parent_recipe_hash':metadata['parent_recipe_hash'],'parent_prediction_sha256':fold['parent_hash'],
          'audit':audit,'stages':stages,'dimensions':20,'not_candidate_performance':True,
          'deployment_models_used':False,'query_labels_used':False,'wall_seconds':time.monotonic()-started,'finished_at':runner.now().isoformat()}
    runner.save(artifact/'DONE.json',done);print(__import__('json').dumps(done,ensure_ascii=False),flush=True)
