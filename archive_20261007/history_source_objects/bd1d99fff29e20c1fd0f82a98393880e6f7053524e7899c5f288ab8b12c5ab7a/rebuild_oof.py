"""Strict fold-train-only parent prediction rebuild.

This adapter never passes hold/query labels to warm.fit_predict.  It requires a
fold-specific warm-expert manifest whose checkpoint metadata binds every expert
to exactly the supplied fold-train global indices.  Existing full-a manifests
are rejected closed rather than relabelled as OOF.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DEFAULT_SNAPSHOT=Path(r"D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b")
DEFAULT_DATA=Path(r"D:\AI+钢铁2\research\20261002_until22\data\dataset.npz")
DEFAULT_MANIFEST_ROOT=Path(r"D:\AI+钢铁2\research\20261002_until22\data\warm_experts")
DEFAULT_PARENT=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\pair_graph_20_causal_v1\run_20261005_030144\parent_capsules")
DEFAULT_PARENT_RECORD=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\pair_graph_20_causal_v1\run_20261005_030144\PARENT_CAPSULE.json")
V18_CAPS=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_projection_v18\caps")

def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def load_module(snapshot:Path):
    src=snapshot/'warm_sharpness.py'; spec=importlib.util.spec_from_file_location('sealed_warm_oof',src); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
def load_manifest(path:Path):
    z=json.loads(path.read_text(encoding='utf-8'))
    if 'refit' not in z or not isinstance(z['refit'],dict): raise ValueError('manifest has no refit stage')
    return z
def verify_entries(manifest:dict,train_global:np.ndarray,query_global:np.ndarray):
    st=manifest['refit']; fit=np.asarray(st.get('fit_idx',[]),dtype=np.int64); query=np.asarray(st.get('query_idx',[]),dtype=np.int64)
    if fit.shape!=train_global.shape or not np.array_equal(fit,train_global): return {'ok':False,'reason':'manifest_refit_fit_idx_mismatch','manifest_fit_len':int(len(fit)),'required_fit_len':int(len(train_global))}
    if query.shape!=query_global.shape or not np.array_equal(query,query_global): return {'ok':False,'reason':'manifest_refit_query_idx_mismatch','manifest_query_len':int(len(query)),'required_query_len':int(len(query_global))}
    if np.intersect1d(fit,query).size: return {'ok':False,'reason':'fit_query_overlap'}
    for e in st.get('entries',[]):
        mp=Path(e['metadata_path']); cp=Path(e['checkpoint_path']); sp=Path(e['source_path'])
        if not (mp.is_file() and cp.is_file() and sp.is_file()): return {'ok':False,'reason':'missing_manifest_artifact'}
        md=json.loads(mp.read_text(encoding='utf-8'))
        if md.get('fit_idx')!=fit.tolist(): return {'ok':False,'reason':'expert_metadata_fit_idx_mismatch'}
        if md.get('fitted_full_data_model_loaded',False) or md.get('query_target_fields',False) or md.get('evaluation_labels_used') is True: return {'ok':False,'reason':'contaminated_expert_metadata'}
        if sha(cp)!=e.get('checkpoint_sha256') or sha(sp)!=e.get('source_sha256') or sha(mp)!=e.get('metadata_sha256'): return {'ok':False,'reason':'artifact_hash_mismatch'}
    return {'ok':True,'entries':len(st.get('entries',[])),'fit_len':int(len(fit)),'query_len':int(len(query))}

def inspect_world(dev:int,fold:int,capsule:Path,parent_capsule:Path,manifest:Path)->dict:
    z=np.load(capsule,allow_pickle=False); p=np.load(parent_capsule,allow_pickle=False)
    required={'schema','X_fit','y_fit','parent_fit_oof','X_query','parent_query','fold_train_0','fold_hold_0','fold_train_1','fold_hold_1','fold_train_2','fold_hold_2'}
    if set(z.files)!=required: raise ValueError('capsule key contract')
    X=np.asarray(z['X_fit']); y=np.asarray(z['y_fit']); parent=np.asarray(z['parent_fit_oof']);
    if X.shape[1]!=22 or y.shape!=(len(X),2) or parent.shape!=y.shape: raise ValueError('capsule shape')
    a=np.asarray(p['a'],dtype=np.int64); tr=np.asarray(z[f'fold_train_{fold}'],dtype=np.int64); ho=np.asarray(z[f'fold_hold_{fold}'],dtype=np.int64)
    if len(a)!=len(X): raise ValueError('parent capsule a does not bind V18 fit rows')
    train_global=a[tr]; hold_global=a[ho]
    m=load_manifest(manifest); gate=verify_entries(m,train_global,hold_global)
    return {'dev':dev,'fold':fold,'capsule':str(capsule),'parent_capsule':str(parent_capsule),'manifest':str(manifest),'fit_rows':int(len(X)),'train_rows':int(len(tr)),'hold_rows':int(len(ho)),'required_train_global_sha256':hashlib.sha256(train_global.tobytes()).hexdigest(),'required_hold_global_sha256':hashlib.sha256(hold_global.tobytes()).hexdigest(),'manifest_gate':gate,'query_labels_loaded':False,'hold_labels_used_for_parent_fit':False}

def rebuild_one(dev:int,fold:int,capsule:Path,parent_capsule:Path,manifest:Path,data:Path,snapshot:Path,out:Path,settings_record:Path=DEFAULT_PARENT_RECORD,seed:int=20261005)->dict:
    z=np.load(capsule,allow_pickle=False); p=np.load(parent_capsule,allow_pickle=False); d=np.load(data,allow_pickle=False)
    X=np.asarray(z['X_fit'],float); y=np.asarray(z['y_fit'],float); po=np.asarray(z['parent_fit_oof'],float); tr=np.asarray(z[f'fold_train_{fold}'],int); ho=np.asarray(z[f'fold_hold_{fold}'],int); a=np.asarray(p['a'],int)
    train_global=a[tr]; hold_global=a[ho]; m=load_manifest(manifest); gate=verify_entries(m,train_global,hold_global)
    rec={'schema':'parent_oof_rebuild_v1','dev':dev,'fold':fold,'seed':int(seed),'query_labels_loaded':False,'hold_labels_used_for_parent_fit':False,'capsule_sha256':sha(capsule),'parent_capsule_sha256':sha(parent_capsule),'manifest_sha256':sha(manifest),'data_sha256':sha(data),'snapshot_source_sha256':sha(snapshot/'warm_sharpness.py'),'manifest_gate':gate}
    if not gate.get('ok'):
        rec['status']='BLOCKED_NO_FOLD_SPECIFIC_WARM_MANIFEST'; rec['blocking_reason']=gate['reason']; out.mkdir(parents=True,exist_ok=True); (out/f'dev{dev}_fold{fold}_OOF_STATUS.json').write_text(json.dumps(rec,indent=2),encoding='utf-8'); return rec
    # This branch is entered only when every expert is independently bound to
    # fold-train.  selected_settings are fixed, so hold labels never enter fit.
    warm=load_module(snapshot); names=d['names'].tolist(); cfg={'objective':'pooled','warm_manifest_path':str(manifest),'warm_entries':m['refit']['entries'],'fit_idx':train_global.tolist(),'query_idx':hold_global.tolist(),'batch_size':128,'learning_rate':.0003,'weight_decay':0.0,'sharp_radius':.05}
    record=json.loads(settings_record.read_text(encoding='utf-8')); saved=dict(record[str(dev)]['selected']); saved['experts']=len(m['refit']['entries'])
    # The query/hold target is intentionally absent from this call.  Only
    # fold-train labels and the frozen parent predictions are supplied.
    fit=warm.fit_predict(cfg,d['X'][train_global],d['y'][train_global],po[tr],d['X'][hold_global],po[ho],names,seed,selected_settings=saved)
    pred=np.asarray(fit['prediction']); out.mkdir(parents=True,exist_ok=True); np.savez_compressed(out/f'dev{dev}_fold{fold}_OOF.npz',valid_idx=ho,pred=pred)
    rec.update({'status':'COMPLETED','prediction_sha256':sha(out/f'dev{dev}_fold{fold}_OOF.npz'),'pred_shape':list(pred.shape)}); (out/f'dev{dev}_fold{fold}_OOF_STATUS.json').write_text(json.dumps(rec,indent=2),encoding='utf-8'); return rec

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dev',type=int,required=True); ap.add_argument('--fold',type=int,required=True); ap.add_argument('--capsule',type=Path); ap.add_argument('--parent-capsule',type=Path); ap.add_argument('--manifest',type=Path); ap.add_argument('--data',type=Path,default=DEFAULT_DATA); ap.add_argument('--snapshot',type=Path,default=DEFAULT_SNAPSHOT); ap.add_argument('--settings-record',type=Path,default=DEFAULT_PARENT_RECORD); ap.add_argument('--out',type=Path,default=HERE/'runs'); ap.add_argument('--run',action='store_true'); a=ap.parse_args(); cap=a.capsule or V18_CAPS/f'dev{a.dev}.npz'; pc=a.parent_capsule or DEFAULT_PARENT/f'dev{a.dev}.npz'; man=a.manifest or DEFAULT_MANIFEST_ROOT/f'dev{a.dev}/manifest.json';
    rec=inspect_world(a.dev,a.fold,cap,pc,man) if not a.run else rebuild_one(a.dev,a.fold,cap,pc,man,a.data,a.snapshot,a.out,a.settings_record); print(json.dumps(rec,indent=2))
if __name__=='__main__': main()
