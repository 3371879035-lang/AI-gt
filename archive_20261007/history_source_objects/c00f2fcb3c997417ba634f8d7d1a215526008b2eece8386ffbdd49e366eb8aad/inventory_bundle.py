"""Metadata/byte-hash inventory only: never deserialize numerical models."""
import hashlib,json,pathlib
P=pathlib.Path(__file__).resolve().parent;R=P.parents[2]
OLD=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20')
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def checked(p,digest):
    p=pathlib.Path(p)
    if not p.is_file() or sha(p)!=digest:raise ValueError('Missing/drifted read-only artifact: '+str(p))
    return dict(path=str(p),sha256=digest)
def main():
    parentpath=R/'assets/frozen_inputs/data/parents_w07/dev0/metadata.json'
    parent=read(parentpath)
    warm=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset\data\warm_experts\dev0\manifest.json')
    pools=read(warm);stages={}
    for stage,trace_name in (('selection','selection_valid'),('refit','outer_valid')):
        trace=next(t for t in parent['fit_trace'] if t['stage']==trace_name)
        info=trace['detail'];full=info['outer_fit'];pool=pools[stage]
        fit=set(trace['fit_idx']);query=set(trace['eval_idx'])
        if fit&query or pool['fit_idx']!=trace['fit_idx'] or pool['query_idx']!=trace['eval_idx']:raise ValueError('Exact ordered current-stage lineage')
        if set(info['calibration_fit_idx'])!=fit or full['member_count']!=19 or len(full['members'])!=13:raise ValueError('Full current stage19 calibration')
        for cal in info['calibration_trace']:
            if not set(cal['fit_idx'])<=fit or not set(cal['eval_idx'])<=fit or set(cal['fit_idx'])&set(cal['eval_idx']):raise ValueError('Calibration escapes FIT')
        canonical=full['canonical_fit'];prefix=canonical['identity'][:24]
        choices=[OLD/'data/canonical_fits'/prefix,OLD/'cache/canonical_data/canonical_fits'/prefix]
        available=[d for d in choices if (d/'FIT.json').is_file()]
        if len(available)!=1:raise ValueError('Unique existing canonical stage bundle required')
        directory=available[0];fitmeta=read(directory/'FIT.json')
        if fitmeta['identity']!=canonical['identity'] or not fitmeta['fit_labels_only'] or fitmeta['fitted_full_data_model_loaded']:raise ValueError('Legal canonical stage')
        artifacts=[checked(directory/'prediction.npy',canonical['prediction_sha256']),checked(directory/'models/ARTIFACT_MANIFEST.json',canonical['models_manifest_sha256'])]
        modelmanifest=read(directory/'models/ARTIFACT_MANIFEST.json')
        for name,digest in modelmanifest['models'].items():artifacts.append(checked(directory/'models'/name,digest))
        members=[]
        if len(pool['entries'])!=13:raise ValueError('Original13 mutable files required')
        for entry,expected in zip(pool['entries'],full['members']):
            meta=read(entry['metadata_path'])
            if meta['identity']!=expected['identity'] or meta['weights_sha256']!=expected['weights_sha256'] or set(meta['fit_idx'])!=fit:raise ValueError('Mutable checkpoint not exact full-stage constituent')
            if meta['evaluation_labels_used'] or not set(meta['inner_train_global_idx'])<=fit or not set(meta['inner_stop_global_idx'])<=fit:raise ValueError('Expert FIT-only internal selection')
            members.append(dict(member=entry['member_id'],coefficient=entry['coefficient'],
                checkpoint=checked(entry['checkpoint_path'],entry['checkpoint_sha256']),
                metadata=checked(entry['metadata_path'],entry['metadata_sha256']),
                source=checked(entry['source_path'],entry['source_sha256']),
                checkpoint_labels_already_touched='Current FIT optimization and current-FIT internal early stop',epochs=meta['epochs']))
        stages[stage]=dict(fit_count=len(fit),query_count=len(query),canonical_directory=str(directory),canonical_artifacts=artifacts,
            mutable13=members,calibration_shift_minutes=info['calibration_shift_minutes'],
            full19_files_available=True,actual_targetfree_full19_replay_passed=False,
            query_truth_loaded=False,numerical_checkpoint_deserializations=0)
    result=dict(status='EXISTING_FULL19_STAGE_FILES_HASHED_REPLAY_UNEXECUTED',parent_metadata=checked(parentpath,sha(parentpath)),
        warm_manifest=checked(warm,sha(warm)),stages=stages,official_arrays_decoded=0,new_model_loads=0,new_fits=0,
        old_roots_modified=False,scope='File inventory is not numerical replay, epoch0 equality or fit authorization')
    (P/'BUNDLE_INVENTORY.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps(dict(status=result['status'],stages={s:dict(fit_count=v['fit_count'],query_count=v['query_count'],full19_files_available=True) for s,v in stages.items()},sha256=sha(P/'BUNDLE_INVENTORY.json')),indent=2))
if __name__=='__main__':main()
