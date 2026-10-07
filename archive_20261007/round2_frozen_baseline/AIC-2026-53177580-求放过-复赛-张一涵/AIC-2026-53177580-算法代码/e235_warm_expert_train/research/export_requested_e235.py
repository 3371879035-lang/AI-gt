"""User-requested high-risk E235 deployment, not a restart of the search.

Fixed median internal-selection epoch; all official training rows are refitted.
Training baselines are row-excluding predictions, not full-fit teacher outputs.
Neither test labels nor official feedback selects parameters or outputs.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, shutil, sys, zipfile
from datetime import datetime, timezone
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'baseline_96p513'
RELEASE=ROOT/'user_requested_E235'
DATA_DIR=None

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
    return obj

def extract(kit,kind,data_dir):
    src=Path(data_dir)
    for suffix in ('samples','features'):
        dst=kit/'data'/f'{kind}_{suffix}.csv';dst.parent.mkdir(exist_ok=True)
        dst.write_bytes((src/f'{kind}_{suffix}.csv').read_bytes())

def w07(frame,kit,runtime,t2models=None,poolpaths=None,shift=None):
    helper=module('_requested_e235_base',kit/'base_inference.py')
    base,parts=runtime.predict_frame(frame,models=t2models or kit/'t2/models',return_parts=True)
    c=read(kit/'FROZEN_SELECTION.json')['candidates'][0]
    assert c['kind']=='w07b' and c['test_batch_mean_neutralisation_removed']
    matrix=[]
    for q in c['members']:
        if 'rebuilt_job' in q:
            path=(poolpaths or {}).get(q['rebuilt_job'],kit/'models'/f'{q["rebuilt_job"]}.pt')
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            source=kit/'source/distribution.py'
            if 'source_sha256' in checkpoint:
                assert checkpoint['source_sha256']==sha(source)
            elif poolpaths is None or q['rebuilt_job'] not in poolpaths:
                raise ValueError('Missing source hash without externally bound fold manifest')
            distribution=module('_requested_e235_pool_source',source)
            recipe=distribution.validate_recipe(checkpoint['recipe'])
            net=distribution._model(len(recipe['input_features']),np.ones((2,2)),checkpoint['cols'],recipe,checkpoint['seed'])
            net.load_state_dict(checkpoint['state_dict']);net.eval()
            arr=(frame[recipe['input_features']].to_numpy(float)-np.asarray(checkpoint['center']))/np.asarray(checkpoint['scale'])
            with torch.no_grad():
                out=np.concatenate([net(torch.tensor(arr[j:j+recipe['batch_size']],dtype=torch.float32)).numpy() for j in range(0,len(arr),recipe['batch_size'])])
            matrix.append(out[:,0,1] if out.ndim==3 else out[:,0])
        else: matrix.append(parts['expert_times'][runtime.SEEDS.index(q['seed'])])
    matrix=np.asarray(matrix,dtype=float)
    time=.5*(.7*parts['actual_baseline_time']+.3*matrix[c['roles']['base6']].mean(0))
    time+=.5*matrix[c['roles']['top16']].mean(0)
    time-=float(c['training_only_calibration_minutes'] if shift is None else shift)
    return np.c_[base[:,0],time]

WE=ROOT/'data/warm_experts'
def _pkg(p):
    """暖启动清单路径解析：包内相对路径以 data/warm_experts 为基准；兼容旧绝对路径。"""
    p=Path(p)
    if p.is_absolute():
        parts=list(p.parts)
        if 'warm_experts' in parts:
            return WE.joinpath(*parts[parts.index('warm_experts')+1:])
        return p
    return WE/p

def prepare_oof(kit,frame,runtime):
    """Reuse three disjoint development queries; predict remaining official rows
    with a verified dev0 teacher that never trained or calibrated on those rows.
    This becomes training data, not a fresh confirmation score.
    """
    n=len(frame);parent=np.full((n,2),np.nan);seen=np.zeros(n,dtype=int);trace=[]
    for i in range(3):
        directory=ROOT/f'data/parents_w07/dev{i}'
        meta=read(directory/'metadata.json')
        with np.load(directory/'predictions.npz',allow_pickle=False) as p:
            tr,va=p['train_idx'].copy(),p['valid_idx'].copy()
            assert not set(tr)&set(va)
            parent[va]=p['valid_pred'];seen[va]+=1
        t=next(q for q in meta['fit_trace'] if q['stage']=='outer_valid')
        assert t['fit_idx']==tr.tolist() and t['eval_idx']==va.tolist()
        assert not meta['full_training_weights_used'] and not t['detail']['full_data_calibration_used']
        for inner in t['detail']['calibration_trace']:
            assert set(inner['fit_idx'])<=set(tr) and not set(inner['fit_idx'])&set(va)
        trace.append({'rows':va.tolist(),'teacher_fit_idx':tr.tolist(),
                      'metadata_sha256':sha(directory/'metadata.json'),
                      'prediction_file_sha256':sha(directory/'predictions.npz')})
    assert np.all(seen<=1)
    remaining=np.where(seen==0)[0]
    m=read(ROOT/'data/parents_w07/dev0/metadata.json')
    t=next(q for q in m['fit_trace'] if q['stage']=='outer_valid')
    fit=set(t['fit_idx']);assert not fit&set(remaining)
    detail=t['detail'];identity=detail['outer_fit']['canonical_fit']['identity']
    previous=ROOT.parent/'20261001_until20'
    directories=[previous/'data/canonical_fits'/identity[:24],previous/'cache/canonical_data/canonical_fits'/identity[:24]]
    old=next(p for p in directories if (p/'FIT.json').exists())
    fm=read(old/'FIT.json')
    assert fm['identity']==identity and sha(old/'models/ARTIFACT_MANIFEST.json')==fm['models_manifest_sha256']
    wm=read(ROOT/'data/warm_experts/dev0/manifest.json')['refit']
    assert wm['fit_idx']==t['fit_idx']
    pools={}
    for e in wm['entries']:
        cp=_pkg(e['checkpoint_path']);mp=_pkg(e['metadata_path'])
        assert sha(cp)==e['checkpoint_sha256']
        assert sha(mp)==e['metadata_sha256']
        em=read(mp);assert em['fit_idx']==t['fit_idx']
        assert sha(kit/'source/distribution.py')==e['source_sha256']==em['source_sha256']
        assert em['weights_sha256']==e['checkpoint_sha256']
        pools[e['member_id']]=cp
    # Replay the same old query before extending the unchanged teacher function.
    va=np.asarray(t['eval_idx'])
    reproduced=w07(frame.iloc[va],kit,runtime,old/'models',pools,detail['calibration_shift_minutes'])
    err=float(np.max(np.abs(reproduced-parent[va])))
    assert err<=1e-8, ('Fold teacher replay mismatch',err)
    parent[remaining]=w07(frame.iloc[remaining],kit,runtime,old/'models',pools,detail['calibration_shift_minutes'])
    seen[remaining]+=1
    assert np.all(seen==1) and np.isfinite(parent).all() and (parent>0).all()
    trace.append({'rows':remaining.tolist(),'teacher_fit_idx':t['fit_idx'],
                  'canonical_identity':identity,'existing_teacher_replay_max_abs':err,
                  'calibration_shift':detail['calibration_shift_minutes'],
                  'only_training_baseline_not_validation':True})
    np.savez_compressed(kit/'evidence/full_training_row_excluding_baseline.npz',parent=parent)
    save(kit/'evidence/OOF_PROVENANCE.json',{'rows':n,'coverage_exactly_once':True,
        'each_row_excluded_from_teacher_fit_and_calibration':True,'traces':trace,
        'all_rows_now_full_training_not_new_holdout':True})
    return parent

def freeze(kit):
    original=read(ROOT/'jobs/E235_WarmExpertSharpness__dev0.json')
    frozen=Path(original['source_directory'])
    if not frozen.is_dir():  # 包内快照回退：材料自带原始源码快照，评审机无需旧研究目录
        frozen=ROOT.parent/'snapshots'/frozen.name
    if not frozen.is_dir(): raise FileNotFoundError('missing packaged source snapshot: '+str(frozen))
    for name,digest in original['source_files'].items(): assert sha(frozen/name)==digest
    selections=[]
    for i in range(3):
        path=ROOT/f'results/E235_WarmExpertSharpness__dev{i}.json';r=read(path)
        assert r['source_hash']==original['source_hash'] and not r['outer_labels_used_for_selection']
        selections.append({'path':str(path),'sha256':sha(path),'epochs':r['selected_settings']['epochs'],
            'local_outer_delta':r['score_delta_vs_same_local_parent'],'seed':r['seed']})
    settings=dict(read(ROOT/'results/E235_WarmExpertSharpness__dev0.json')['selected_settings'])
    settings['epochs']=int(np.median([q['epochs'] for q in selections]))
    record={'candidate':'E235_WarmExpertSharpness_FullRefit','settings':settings,'seed':original['seed'],
        'config':original['config'],'epoch_rule':'Median of all three original internal selections, 1/16/11 -> 11. No best outer fold, official score, or test predictions select epochs.',
        'selection_sources':selections,'original_frozen_source_hash':original['source_hash'],
        'training_dataset_sha256':sha(ROOT/'data/dataset.npz'),
        'train_zip_sha256':sha(DATA_DIR/'train_samples.csv'),'test_zip_sha256':sha(DATA_DIR/'test_samples.csv'),
        'risk':'Initial mean +0.002209; training-order confirmation -0.011363/+0.002072/-0.016770. No robust gain or official score claimed.',
        'explicit_user_request_after_research_closeout':True,'search_or_daemon_restarted':False,
        'freeze_time_utc':datetime.now(timezone.utc).isoformat()}
    save(kit/'DEPLOYMENT_FREEZE.json',record)
    shutil.copyfile(frozen/'sharpness.py',kit/'sharpness.py')
    src=(frozen/'warm_sharpness.py').read_text('utf-8')
    old="    _validate_scope(config, entries, len(x), len(query_x))"
    assert src.count(old)==1
    new="""    if config.get('deployment_only', False):
        if selection_y is not None or selected_settings is None:
            raise ValueError('Full deployment cannot perform held-out selection')
        from deployment_scope import validate_full_refit
        validate_full_refit(config, entries, len(x), len(query_x))
    else:
        _validate_scope(config, entries, len(x), len(query_x))"""
    (kit/'warm_sharpness.py').write_text(src.replace(old,new),'utf-8')
    save(kit/'evidence/SOURCE_ADAPTATION.json',{'research_source_sha256':sha(frozen/'warm_sharpness.py'),
        'deployment_source_sha256':sha(kit/'warm_sharpness.py'),
        'only_change':'Explicit full-refit provenance validator for full-training checkpoints. Existing development validator and learning mechanism retained.',
        'unchanged_optimizer_source_sha256':sha(kit/'sharpness.py')})
    return record

def train(resume=False,data_dir=None):
    global DATA_DIR
    DATA_DIR=Path(data_dir).resolve()
    kit=RELEASE/'MODEL_REPRODUCTION'
    if kit.exists():
        if not resume or (kit/'e235_model.joblib').exists():
            raise RuntimeError('Refuse to overwrite existing trained candidate')
        save(kit/'evidence/PRETRAIN_ENGINEERING_REPAIR.json',{'failed_stage':'row-excluding teacher inference before any training',
             'cause':'Fold-local checkpoints do not contain the optional module field used by older deployment helper.',
             'repair':'Read the hash-bound distribution source explicitly, preserving recipes and trained parameters.',
             'not_algorithm_performance_evidence':True})
    else:
        base_kit=BASE/'MODEL_REPRODUCTION'
        if not base_kit.is_dir():
            # 复用随包推理包，避免在训练子包里重复一份完整模型副本（多候选路径，适配被复制到工作目录的情形）
            cands=[BASE.parent/'e235_warm_expert',BASE.parent.parent/'e235_warm_expert',
                   ROOT.parent/'e235_warm_expert',ROOT.parent.parent/'e235_warm_expert']
            base_kit=next((c for c in cands if c.is_dir()),None)
            if base_kit is None: raise FileNotFoundError('missing base kit (e235_warm_expert)')
        shutil.copytree(base_kit,kit,ignore=shutil.ignore_patterns('e235_model.joblib'))
    (kit/'evidence').mkdir(exist_ok=True)
    for name in ('deployment_scope.py','run_requested_e235.py'):
        shutil.copyfile(ROOT/name,kit/name)
    shutil.copyfile(Path(__file__),kit/'export_requested_e235.py')
    record=freeze(kit)
    extract(kit,'train',data_dir);extract(kit,'test',data_dir)
    torch.set_num_threads(1)
    runtime=module('_requested_e235_runtime',kit/'t2/runtime.py')
    frame=runtime.read_frame(kit/'data','train');pure=frame.drop(columns=['tap_iron','tap_time_len'])
    x=frame[runtime.FEATURES].to_numpy(float);y=frame[['tap_iron','tap_time_len']].to_numpy(float)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:
        assert np.array_equal(x,d['X']) and np.array_equal(y,d['y']) and np.array_equal(frame.sample_id.to_numpy(),d['ids'])
    parent=prepare_oof(kit,pure,runtime)
    print(json.dumps({'stage':'row_excluding_training_baseline_ready','rows':len(x)}),flush=True)
    w=read(ROOT/'data/warm_experts/dev0/manifest.json')['refit']['entries'];entries=[]
    pm=read(kit/'PARAMETER_MANIFEST.json')
    for entry in w:
        cp=kit/'models'/f'{entry["member_id"]}.pt';src=kit/'source/distribution.py'
        assert sha(cp)==pm['models/'+cp.name] and sha(src)==entry['source_sha256']
        ck=torch.load(cp,map_location='cpu',weights_only=True);assert ck['source_sha256']==sha(src)
        mp=kit/'evidence'/f'{entry["member_id"]}_FULL_REFIT_ORIGIN.json'
        save(mp,{'fit_idx':list(range(2754)),'fit_labels_only':True,'evaluation_labels_used':False,
            'fitted_full_data_model_loaded':True,'query_target_fields':False,'source_sha256':sha(src),
            'weights_sha256':sha(cp),'origin':'Previously frozen official full-training expert; permitted only for deployment refit, never validation.',
            'training_zip_sha256':record['train_zip_sha256']})
        entries.append({**entry,'checkpoint_path':str(cp),'checkpoint_sha256':sha(cp),
            'metadata_path':str(mp),'metadata_sha256':sha(mp),'source_path':str(src),'source_sha256':sha(src)})
    sys.path.insert(0,str(kit))
    mod=module('_requested_e235_training',kit/'warm_sharpness.py')
    cfg={**record['config'],'deployment_only':True,'warm_entries':entries,'fit_idx':list(range(2754)),
         'query_idx':[0],'training_dataset_sha256':record['training_dataset_sha256'],
         'expected_training_dataset_sha256':record['training_dataset_sha256']}
    updates=[]
    def progress():
        updates.append(len(updates)+1)
        print(json.dumps({'stage':'full_refit','epoch':len(updates),'fixed_epochs':record['settings']['epochs']}),flush=True)
    result=mod.fit_predict(cfg,x,y,parent,x[:1],parent[:1],runtime.FEATURES,record['seed'],
        selected_settings=record['settings'],callback=progress)
    modelpath=kit/'e235_model.joblib';result['model'].save(modelpath)
    restored=mod.JointExperts.load(modelpath)
    assert np.array_equal(restored.predict(x[:5],parent[:5]),result['model'].predict(x[:5],parent[:5]))
    save(kit/'evidence/FULL_REFIT.json',{'settings':result['selected_settings'],'curves':result['curves'],
        'training_rows':2754,'model_sha256':sha(modelpath),'test_inputs_not_passed_to_training':True,
        'test_labels_used':False,'official_feedback_used':False,'training_error_not_validation':True,
        'full_fit_initializers_only_used_for_final_deployment':True})
    # Freeze the actual inference kit including weights and source hashes.
    actual={p.relative_to(kit).as_posix():sha(p) for p in kit.rglob('*')
            if p.is_file() and (p.suffix in ('.py','.pt','.joblib') or p.name=='FROZEN_SELECTION.json')}
    save(kit/'E235_ARTIFACT_MANIFEST.json',actual)
    print(json.dumps({'stage':'model_ready','release':str(RELEASE),'model_sha256':sha(modelpath)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train']);p.add_argument('--resume',action='store_true')
    p.add_argument('--data-dir',type=Path,required=True,help='官方数据目录（含 train_samples.csv / test_features.csv 等四表）')
    a=p.parse_args();train(a.resume,a.data_dir)
