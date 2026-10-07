"""Freeze minimal scientific C063 controls without unused FIT-parent OOF scores."""
from pathlib import Path
import argparse,shutil,ast
import numpy as np
import pandas as pd
from common import read,save,sha,fingerprint,module

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parents[2]
RECOVERY=ROOT.parent
DATA=RESEARCH/'overnight_20260930/data'
NIGHT=RESEARCH/'overnight_20261001'
ORIGINAL=RECOVERY/'git_source/snapshots/24ba3f6e713d67f4a44d/warm_channel_coupling.py'
DIST=RESEARCH/'five_candidates_20260930/source/distribution.py'
RUNTIME=RESEARCH/'overnight_20260930/canonical_source/runtime.py'

def adapter(original):
    # Only unused FIT diagnostics are removed. All model classes, training,
    # random permutations, optimizer, clipping, checkpoint and query inference
    # remain text-identical to the historical snapshot.
    text=original
    for before,after in [
        ('p=model.predict(qx,qparent);tp=model.predict(x,parent)','p=model.predict(qx,qparent)'),
        ("                     'train_composition_oof_parent_mae':float(abs(tp[:,1]-y[:,1]).mean()),\n",''),
        ("'train_prediction':model.predict(x,parent)","'train_prediction':None")]:
        if text.count(before)!=1:raise ValueError('Historical diagnostic patch anchor differs')
        text=text.replace(before,after)
    tree=ast.parse(text)
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='fit_predict')
    if any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and x.id=='parent' for x in ast.walk(fn)):raise ValueError('FIT parent still used')
    return text

def tiny_gate(snapshot,bank,binding):
    original=module('_exact_original_C063_tiny',snapshot/'warm_channel_coupling_original.py')
    amended=module('_C063_no_unused_diagnostics_tiny',snapshot/'warm_channel_coupling_adapter.py')
    warm=binding['existing_outer_warm_initializers'][0];wm=read(warm['metadata_path'])
    fit=np.asarray(wm['fit_idx'][:48]);query=np.asarray(wm['fit_idx'][48:64])
    x,y,names=bank['X'],bank['y'],bank['names'].tolist()
    parent=y[fit].copy();qparent=y[query].copy()
    config=dict(coupling='bilinear',readout='direct',max_epochs=10,member_coefficient=binding['member_coefficient'],
        warm_checkpoint_path=warm['checkpoint_path'],warm_checkpoint_sha256=warm['checkpoint_sha256'],
        warm_source_path=str(snapshot/'distribution.py'),warm_source_sha256=sha(snapshot/'distribution.py'))
    a=original.fit_predict(config,x[fit],y[fit],parent,x[query],qparent,names,261001,selection_y=y[query])
    b=original.fit_predict(config,x[fit],y[fit],parent*17,x[query],qparent,names,261001,selection_y=y[query])
    c=amended.fit_predict(config,x[fit],y[fit],None,x[query],qparent,names,261001,selection_y=y[query])
    import torch
    for other in (b,c):
        if not np.array_equal(a['prediction'],other['prediction']) or a['selected_settings']!=other['selected_settings']:raise ValueError('Unused diagnostic changed query/selection')
        for k,v in a['model'].coupling.state_dict().items():
            if not torch.equal(v,other['model'].coupling.state_dict()[k]):raise ValueError('Unused diagnostic changed optimizer parameters')
        ca=[{k:v for k,v in row.items() if k!='train_composition_oof_parent_mae'} for row in a['curves']]
        cb=[{k:v for k,v in row.items() if k!='train_composition_oof_parent_mae'} for row in other['curves']]
        if ca!=cb:raise ValueError('Optimizer/selection trajectory differs')
    path=ROOT/'tiny_model.joblib';c['model'].save(path)
    restored=amended.WarmChannelCoupling.load(path)
    if not np.array_equal(c['prediction'],restored.predict(x[query],qparent)):raise ValueError('Tiny saved inference differs')
    fixed=amended.fit_predict(config,x[fit],y[fit],None,x[query],qparent,names,261001,selected_settings={'epochs':2,'coupling':'bilinear','readout':'direct'})
    if not np.array_equal(fixed['prediction'][:,0],qparent[:,0]):raise ValueError('Iron changed')
    try:amended.fit_predict(config,x[fit],y[fit],None,x[query],qparent,names,261001,selected_settings={'epochs':0,'coupling':'bilinear','readout':'direct'},selection_y=y[query])
    except ValueError:pass
    else:raise ValueError('Outer targets accepted')
    return dict(passed=True,checks=['Original query/selection/parameters exact under arbitrary FIT-parent diagnostic change',
        'Adapter query/selection/parameters/optimizer checkpoint curves exact to original',
        'Adapter fit_predict never loads FIT-parent argument','Saved inference exact','Iron exact',
        'Frozen outer rejects supplied selection labels'],scientific_generalization_claim=False,
        original_sha256=sha(snapshot/'warm_channel_coupling_original.py'),adapter_sha256=sha(snapshot/'warm_channel_coupling_adapter.py'))

def prepare():
    if (ROOT/'SESSION.json').exists():raise ValueError('Already prepared; do not overwrite a frozen session')
    snapshot=ROOT/'snapshot';snapshot.mkdir(parents=True,exist_ok=True)
    for name in ('common.py','worker.py','controller.py','metric.py'):
        shutil.copy2(ROOT/name,snapshot/name)
    shutil.copy2(DIST,snapshot/'distribution.py')
    shutil.copy2(ORIGINAL,snapshot/'warm_channel_coupling_original.py')
    (snapshot/'warm_channel_coupling_adapter.py').write_text(adapter(ORIGINAL.read_text(encoding='utf-8')),encoding='utf-8')
    recipe=read(RECOVERY/'PRIVATE_W07_RECIPE_RECOVERY.json');binding=read(RECOVERY/'C063_WARM_BINDING_RECOVERY.json')
    protocol=read(DATA/'protocol.json');bank=np.load(DATA/'dataset.npz',allow_pickle=False)
    if sha(DIST)!=recipe['source_sha256'] or sha(DATA/'dataset.npz')!=protocol['dataset_sha256']:raise ValueError('Scientific source/data changed')
    gate=tiny_gate(snapshot,bank,binding);save(ROOT/'TINY_GATE.json',gate)
    runtime=module('_matched_canonical_inference',RUNTIME)
    contextdir=ROOT/'contexts';contextdir.mkdir(exist_ok=True)
    jobs=[];plans={};canonical_gates=[];inner_map=read(ROOT.parents[1]/'deep_transformer/SESSION.json')['plans']
    sourcehash={p.name:sha(p) for p in snapshot.iterdir() if p.is_file()}
    id_to_row={str(v):i for i,v in enumerate(bank['ids'])};names=bank['names'].tolist()
    for fold in ('dev0','dev1','dev2'):
        path=next((DATA/'parents/canonical_fixed_T2_seven_network_v1'/fold).glob('*/metadata.json'));meta=read(path)
        traces={x['stage']:x for x in meta['fit_trace']};inner=np.load(inner_map[fold]['inner'],allow_pickle=False)
        a=np.array([id_to_row[str(v)] for v in inner['fit_ids']],dtype=np.int64)
        b=np.array([id_to_row[str(v)] for v in inner['query_ids']],dtype=np.int64)
        main=traces['selection_valid']
        if not np.array_equal(main['fit_idx'],a) or not np.array_equal(main['eval_idx'],b):raise ValueError('Actual current inner roles/order differ')
        rawplans=[]
        for role in ['selection_valid']+[f'selection_train_oof/inner{i}' for i in range(3)]:
            trace=traces[role];fit=np.asarray(trace['fit_idx'],dtype=np.int64);query=np.asarray(trace['eval_idx'],dtype=np.int64)
            if len(np.intersect1d(fit,query)) or not set(fit).issubset(set(a)) or not set(query).issubset(set(a)|set(b)):raise ValueError('Raw FIT roles invalid')
            fitdir=DATA/'canonical_fits'/trace['detail']['identity'][:24];cm=read(fitdir/'FIT.json')
            if sha(fitdir/'prediction.npy')!=cm['prediction_sha256'] or sha(fitdir/'models/ARTIFACT_MANIFEST.json')!=cm['models_manifest_sha256']:raise ValueError('Canonical artifact changed')
            frame=pd.DataFrame(bank['X'][query],columns=names);frame.insert(0,'sample_id',bank['ids'][query])
            pred,parts=runtime.predict_frame(frame,models=fitdir/'models',return_parts=True);cached=np.load(fitdir/'prediction.npy',allow_pickle=False)
            if not np.allclose(pred,cached,rtol=0,atol=1e-8):raise ValueError('Canonical saved forward differs')
            key=fold+'_'+role.replace('/','_');context=contextdir/(key+'.npz')
            np.savez_compressed(context,fit_x=bank['X'][fit],fit_y=bank['y'][fit],fit_ids=bank['ids'][fit],fit_idx=fit,
                query_x=bank['X'][query],query_ids=bank['ids'][query],query_idx=query,names=bank['names'],
                canonical_prediction=pred,canonical_expert_times=parts['expert_times'],canonical_actual_baseline_time=parts['actual_baseline_time'])
            canonical_gates.append(dict(fold=fold,role=role,canonical_identity=trace['detail']['identity'],
                manifest_sha256=sha(fitdir/'models/ARTIFACT_MANIFEST.json'),max_abs_replay_error=float(np.max(np.abs(pred-cached))),
                fit_query_ID_disjoint=True,existing_FIT_models_reused_without_training=True))
            member_ids={}
            for jid,member in recipe['jobs'].items():
                ident=fingerprint(dict(job=member,fit_indices=fit.tolist(),data=protocol['dataset_sha256'],source=recipe['source_sha256']))
                existing=NIGHT/'cache/w07_members'/ident[:24];taskid=key+'_'+jid
                out=ROOT/'artifacts'/taskid;job=dict(id=taskid,kind='teacher',session=str(ROOT/'SESSION.json'),out=str(out),
                    context=str(context),context_sha256=sha(context),member_job=member,member_identity=ident)
                if (existing/'MODEL.json').exists():
                    em=read(existing/'MODEL.json')
                    if em['identity']!=ident or em['source_sha256']!=recipe['source_sha256'] or em['evaluation_labels_used'] is not False or sha(existing/'weights.pt')!=em['weights_sha256']:raise ValueError('Existing member reuse failed')
                    job.update(reuse_weights=str(existing/'weights.pt'),reuse_weights_sha256=em['weights_sha256'])
                jobpath=ROOT/'jobs'/(taskid+'.json');save(jobpath,job);jobs.append(str(jobpath));member_ids[jid]=taskid
            rawplans.append(dict(role=role,key=key,context=str(context),context_sha256=sha(context),members=member_ids))
        outer=np.load(inner_map[fold]['outer'],allow_pickle=False);done=read(NIGHT/'artifacts'/('W07b_baseline_'+fold)/'DONE.json')
        wp=np.load(done['prediction_path'],allow_pickle=False)
        if sha(done['prediction_path'])!=done['prediction_sha256'] or not np.array_equal(bank['ids'][wp['train_idx']],outer['fit_ids']) or not np.array_equal(bank['ids'][wp['valid_idx']],outer['query_ids']):raise ValueError('Outer W07 cache binding failed')
        warm=next(v for v in binding['existing_outer_warm_initializers'] if v['fold']==fold)
        wm=read(warm['metadata_path'])
        if not np.array_equal(wm['fit_idx'],wp['train_idx']) or sha(warm['checkpoint_path'])!=warm['checkpoint_sha256']:raise ValueError('Outer exact warm roles differ')
        op=contextdir/(fold+'_outer.npz')
        np.savez_compressed(op,fit_x=bank['X'][wp['train_idx']],fit_y=bank['y'][wp['train_idx']],fit_idx=wp['train_idx'],
            fit_ids=outer['fit_ids'],query_x=bank['X'][wp['valid_idx']],query_ids=outer['query_ids'],names=bank['names'],query_parent=wp['valid_pred'])
        truthpath=ROOT/'metrics_only'/(fold+'.npz');truthpath.parent.mkdir(exist_ok=True)
        np.savez_compressed(truthpath,query_ids=outer['query_ids'],query_y=bank['y'][wp['valid_idx']])
        ct=traces['outer_valid'];t2dir=DATA/'canonical_fits'/ct['detail']['identity'][:24]
        plans[fold]=dict(raw_plans=rawplans,inner_data=inner_map[fold]['inner'],inner_data_sha256=sha(inner_map[fold]['inner']),
            outer_context=str(op),outer_context_sha256=sha(op),outer_warm=warm,
            outer_W07_origin=dict(done_path=str(NIGHT/'artifacts'/('W07b_baseline_'+fold)/'DONE.json'),prediction_sha256=done['prediction_sha256']),
            outer_T2_prediction_path=str(t2dir/'prediction.npy'),outer_T2_prediction_sha256=sha(t2dir/'prediction.npy'),
            metric_truth_path=str(truthpath),metric_truth_sha256=sha(truthpath))
    save(ROOT/'CANONICAL_REPLAY_GATE.json',dict(passed=True,records=canonical_gates,model_fits_started=0))
    session=dict(schema='minimal_matched_C063_v1',root=str(ROOT),snapshot=str(snapshot),sources=sourcehash,
        original_Git_commit='456f589b6f83ba0ce12ab42bce684f92bc8d462c',original_C063_source_sha256=sha(ORIGINAL),
        warm_source_sha256=sha(DIST),runtime_path=str(RUNTIME),runtime_sha256=sha(RUNTIME),
        dataset_sha256=sha(DATA/'dataset.npz'),protocol_sha256=sha(DATA/'protocol.json'),scientific_recipe=recipe,
        plans=plans,teacher_jobs=jobs,resource=dict(max_workers=2,cpu_start_max_percent=92,free_ram_min_gb=3),
        stop_at='2026-10-03T03:00:00+00:00',inner_seed=261001,
        unused_FIT_parent_diagnostics_omitted=True,complete_original_858_nested_protocol=False,
        query_labels_absent_from_teacher_and_outer_worker=True,canonical_models_retrained=False,
        original_wrapper_hash_not_claimed_equal=True,official_scores_used_for_fit=False,prepared_only=True)
    save(ROOT/'SESSION.json',session)
    save(ROOT/'STATE.json',dict(stage='teachers',active={},completed=[],failed=[],head_jobs=[],prepared_only=True))
    print({'prepared':True,'teacher_jobs':len(jobs),'teacher_new_models':sum(not read(p).get('reuse_weights') for p in jobs),
        'canonical_replays':len(canonical_gates),'max_workers':2,'long_training_started':False})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare']);parser.parse_args();prepare()
