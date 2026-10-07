"""Two additional user-requested Oct2 exploratory deployments.

Existing E217 and E215 mechanisms; no new model search or parameter sweep.
All budgets are frozen from the original internal-selection epoch medians.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,os,shutil,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
RELEASE=ROOT/'user_requested_more_candidates'
ORIGIN=ROOT/'user_requested_E235/MODEL_REPRODUCTION'
IDENTITIES=['E217_CorrectedPooledControl','E215_IndividualExpertSupervision']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def main():
    kit=RELEASE/'MODEL_REPRODUCTION'
    if kit.exists():raise RuntimeError('Do not overwrite existing deployment kit')
    # All copied checkpoints already have the full-training lineage and source bindings.
    for name,digest in read(ORIGIN/'E235_ARTIFACT_MANIFEST.json').items():
        assert sha(ORIGIN/name)==digest
    shutil.copytree(ORIGIN,kit)
    shutil.copyfile(ROOT/'run_requested_more.py',kit/'run_requested_more.py')
    shutil.copyfile(Path(__file__),kit/'export_requested_more.py')
    records=[];sources=set()
    for identity in IDENTITIES:
        job=read(ROOT/f'jobs/{identity}__dev0.json');frozen=Path(job['source_directory'])
        for name,digest in job['source_files'].items():assert sha(frozen/name)==digest
        origins=[]
        for fold in range(3):
            p=ROOT/f'results/{identity}__dev{fold}.json';r=read(p)
            assert r['source_hash']==job['source_hash'] and not r['outer_labels_used_for_selection']
            origins.append({'result_sha256':sha(p),'fold':r['fold'],'epochs':r['selected_settings']['epochs'],
                'same_parent_local_delta':r['score_delta_vs_same_local_parent']})
        settings=dict(read(ROOT/f'results/{identity}__dev0.json')['selected_settings'])
        settings['epochs']=int(np.median([q['epochs'] for q in origins]))
        records.append({'id':identity,'config':job['config'],'seed':job['seed'],'settings':settings,
            'selection_sources':origins,'local_mean_delta':float(np.mean([q['same_parent_local_delta'] for q in origins])),
            'epoch_rule':'Median of all three original internal-selection epochs. No outer-best fold or official/test score selects budget.',
            'original_source_hash':job['source_hash'],'source_path':str(frozen/'member_objective.py'),
            'risk':'Reused development folds, weak evidence; no independent confirmation or official score.'})
        sources.add(frozen/'member_objective.py')
    assert len(sources)==1
    srcpath=next(iter(sources));src=srcpath.read_text('utf-8')
    old='    _validate_scope(config, entries, len(x), len(query_x))'
    assert src.count(old)==1
    replacement="""    if config.get('deployment_only', False):
        if selection_y is not None or selected_settings is None:
            raise ValueError('Full deployment cannot perform held-out selection')
        from deployment_scope import validate_full_refit
        validate_full_refit(config, entries, len(x), len(query_x))
    else:
        _validate_scope(config, entries, len(x), len(query_x))"""
    (kit/'member_objective.py').write_text(src.replace(old,replacement),'utf-8')
    freeze={'candidates':records,'freeze_time_utc':datetime.now(timezone.utc).isoformat(),
        'training_rows':2754,'training_dataset_sha256':sha(ROOT/'data/dataset.npz'),
        'reused_oof_provenance_sha256':sha(kit/'evidence/OOF_PROVENANCE.json'),
        'reused_training_oof_arrays_sha256':sha(kit/'evidence/full_training_row_excluding_baseline.npz'),
        'test_labels_used':False,'official_feedback_used':False,'explicit_user_request_after_closeout':True,
        'search_daemon_restarted':False,'source_adaptation_only':'Explicit deployment scope validator; objectives, optimizer, network and all development checks unchanged.',
        'research_source_sha256':sha(srcpath),'deployment_source_sha256':sha(kit/'member_objective.py')}
    save(kit/'MORE_DEPLOYMENT_FREEZE.json',freeze)
    torch.set_num_threads(1);sys.path.insert(0,str(kit))
    rt=module('_more_runtime',kit/'t2/runtime.py');frame=rt.read_frame(kit/'data','train')
    x=frame[rt.FEATURES].to_numpy(float);y=frame[['tap_iron','tap_time_len']].to_numpy(float)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:
        assert np.array_equal(x,d['X']) and np.array_equal(y,d['y']) and np.array_equal(frame.sample_id.to_numpy(),d['ids'])
    with np.load(kit/'evidence/full_training_row_excluding_baseline.npz',allow_pickle=False) as d:parent=d['parent'].copy()
    assert parent.shape==(2754,2) and np.isfinite(parent).all()
    warm=read(ROOT/'data/warm_experts/dev0/manifest.json')['refit']['entries'];entries=[]
    for e in warm:
        cp=kit/'models'/f'{e["member_id"]}.pt';mp=kit/'evidence'/f'{e["member_id"]}_FULL_REFIT_ORIGIN.json';sp=kit/'source/distribution.py'
        entries.append({**e,'checkpoint_path':str(cp),'checkpoint_sha256':sha(cp),'metadata_path':str(mp),
            'metadata_sha256':sha(mp),'source_path':str(sp),'source_sha256':sha(sp)})
    model=module('_more_member_objective',kit/'member_objective.py')
    for record in records:
        config={**record['config'],'deployment_only':True,'warm_entries':entries,'fit_idx':list(range(2754)),
            'query_idx':[0],'training_dataset_sha256':freeze['training_dataset_sha256'],
            'expected_training_dataset_sha256':freeze['training_dataset_sha256']}
        ticks=[]
        def progress():
            ticks.append(1)
            if len(ticks)==1 or len(ticks)%10==0 or len(ticks)==record['settings']['epochs']:
                print(json.dumps({'candidate':record['id'],'stage':'full_refit','epoch':len(ticks),'fixed_epochs':record['settings']['epochs']}),flush=True)
        result=model.fit_predict(config,x,y,parent,x[:1],parent[:1],rt.FEATURES,record['seed'],
            selected_settings=record['settings'],callback=progress)
        target=kit/'adapters'/f'{record["id"]}.joblib';target.parent.mkdir(exist_ok=True);result['model'].save(target)
        restored=model.JointExperts.load(target)
        assert np.array_equal(restored.predict(x[:5],parent[:5]),result['model'].predict(x[:5],parent[:5]))
        save(kit/'evidence'/f'{record["id"]}_FULL_REFIT.json',{'settings':result['selected_settings'],
            'curves':result['curves'],'training_rows':2754,'model_sha256':sha(target),
            'test_inputs_not_passed_to_training':True,'test_labels_used':False,'official_feedback_used':False,
            'training_error_not_validation':True,'full_fit_initializers_only_used_for_final_deployment':True})
        print(json.dumps({'candidate':record['id'],'stage':'model_ready','model_sha256':sha(target)}),flush=True)
    files={p.relative_to(kit).as_posix():sha(p) for p in kit.rglob('*')
        if p.is_file() and (p.suffix in ('.py','.pt','.joblib') or p.name in ('FROZEN_SELECTION.json','MORE_DEPLOYMENT_FREEZE.json'))}
    save(kit/'MORE_ARTIFACT_MANIFEST.json',files)
    print(json.dumps({'stage':'both_models_ready','release':str(RELEASE)}),flush=True)
if __name__=='__main__':main()
