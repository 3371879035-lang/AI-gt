"""Read-only own-workspace metadata audit. No fitting or hidden-target inference."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parents[1]
NIGHT=RESEARCH/'overnight_20261001'
DATA=RESEARCH/'overnight_20260930/data'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def idxkey(values):return hashlib.sha256(np.asarray(sorted(values),dtype=np.int64).tobytes()).hexdigest()
def arrayhash(values):return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


def main():
    recovered=read(ROOT/'C063_SOURCE_RECOVERY.json')
    protocol=read(DATA/'protocol.json');bank=np.load(DATA/'dataset.npz',allow_pickle=False)
    ids=bank['ids'];current=read(ROOT.parent/'deep_transformer/SESSION.json')
    existing=[];byfit={};runtimes=[]
    for path in sorted((NIGHT/'cache/w07_members').glob('*/MODEL.json')):
        meta=read(path);weights=path.parent/'weights.pt'
        valid=weights.exists() and sha(weights)==meta['weights_sha256']
        record=dict(metadata_path=str(path),metadata_sha256=sha(path),weights_path=str(weights),
            weights_sha256=meta['weights_sha256'],valid=valid,fit_index_set_sha256=idxkey(meta['fit_idx']),
            n_fit=len(meta['fit_idx']),job_id=meta['job']['id'],seed=meta['job']['seed'],
            source_sha256=meta['source_sha256'],runtime_seconds=float(meta['runtime_seconds']),
            evaluation_labels_used=meta['evaluation_labels_used'])
        existing.append(record);byfit.setdefault(record['fit_index_set_sha256'],[]).append(record)
        runtimes.append(record['runtime_seconds'])
    if not all(r['valid'] and not r['evaluation_labels_used'] for r in existing):raise ValueError('Existing W07 cache hash/role failure')
    details=[];allsets={};reusedsets=set();newsets=set();partialsets=set();cachedcal=[]
    recipe=None
    for fold,plan in current['plans'].items():
        done=read(NIGHT/'artifacts'/f'W07b_baseline_{fold}'/'DONE.json')
        recipe=done['source_contract']['w07_recipe']
        parent=np.load(done['prediction_path'],allow_pickle=False)
        tr=parent['train_idx'];va=parent['valid_idx']
        if not np.array_equal(ids[tr],np.load(plan['outer'],allow_pickle=False)['fit_ids']):raise ValueError('Outer actual FIT IDs differ')
        if not np.array_equal(ids[va],np.load(plan['outer'],allow_pickle=False)['query_ids']):raise ValueError('Outer actual query IDs differ')
        # Existing W07 baseline is OUTER ONLY, not the inner/row-excluding bundle.
        inner=np.load(plan['inner'],allow_pickle=False)
        id_to_index={str(v):i for i,v in enumerate(ids)}
        a=np.array([id_to_index[str(v)] for v in inner['fit_ids']],dtype=np.int64)
        b=np.array([id_to_index[str(v)] for v in inner['query_ids']],dtype=np.int64)
        if set(a)|set(b)!=set(tr) or set(a)&set(b):raise ValueError('Current inner partition differs')
        needed={}
        for role,rows in [('inner_FIT',a),('outer_FIT',tr)]:
            # Calibrated W07 uses own-FIT 3-fold calibration for every predictor
            # call, including nested row-excluding teachers.
            basic=[rows]+[rows[x] for x,_ in KFold(protocol['parent_oof_splits'],shuffle=True,random_state=protocol['parent_oof_seed']).split(rows)]
            for level,fit in enumerate(basic):
                needed.setdefault(idxkey(fit),dict(rows=fit,roles=[]))['roles'].append(role+('/query' if level==0 else '/OOF'+str(level-1)))
                for ci,(x,_) in enumerate(KFold(protocol['parent_oof_splits'],shuffle=True,random_state=protocol['parent_oof_seed']).split(fit)):
                    subset=fit[x];needed.setdefault(idxkey(subset),dict(rows=subset,roles=[]))['roles'].append(role+'/calibration'+str(level)+'/'+str(ci))
        records=[]
        for key,value in needed.items():
            matches=byfit.get(key,[]);existing_jobs={r['job_id'] for r in matches}
            expected_jobs=set(recipe['jobs'])
            matched=[r for r in matches if r['job_id'] in expected_jobs and r['source_sha256']==recipe['source_sha256']]
            unique={r['job_id'] for r in matched};missing=sorted(expected_jobs-unique)
            rec=dict(fit_index_set_sha256=key,n_fit=len(value['rows']),roles=value['roles'],
                existing_valid_W07_members=len(unique),required_W07_members=13,missing_job_ids=missing,
                matched_metadata_paths=[r['metadata_path'] for r in matched])
            records.append(rec);allsets[key]=rec
            if not missing:reusedsets.add(key)
            elif unique:partialsets.add(key)
            else:newsets.add(key)
        cache=Path(done['metadata_path']);meta=read(cache)
        cache_ok=sha(cache)==done['metadata_sha256'] and sha(done['prediction_path'])==done['prediction_sha256']
        cachedcal.append(dict(fold=fold,prediction_path=done['prediction_path'],valid=cache_ok,
            rows=len(va),fit_rows=len(tr),parent_recipe_hash=done['parent_recipe_hash'],
            actual_current_outer_IDS_exact=True,inner_parent_absent=True,
            full_data_calibration_used=meta['full_data_calibration_used']))
        details.append(dict(fold=fold,outer_fit=len(tr),outer_query=len(va),inner_fit=len(a),inner_query=len(b),
            raw_fit_sets_needed=len(needed),existing_complete_sets=sum(not r['missing_job_ids'] for r in records),
            new_members=sum(len(r['missing_job_ids']) for r in records),sets=records))
    expected_source=recipe['source_sha256'];source=RESEARCH/'five_candidates_20260930/source/distribution.py'
    actual_source=sha(source);source_ok=actual_source==expected_source
    if not source_ok:raise ValueError('Cached scientific W07 source mismatch')
    warm=read(RESEARCH/'bold_search_20261002/function_origin_v12/DATA_MANIFEST.json')['plans']
    warm_records=[]
    for fold,plan in warm.items():
        for stage in ('inner','outer'):
            p=Path(plan[stage+'_context'])
            warm_records.append(dict(fold=fold,stage=stage,path=str(p),sha256=sha(p),
                hash_exact=sha(p)==plan[stage+'_context_sha256'],canonical_T2_seven_network_only=True,
                exact_C063_warm_checkpoint_binding_proven=False))
    new_member_count=sum(len(r['missing_job_ids']) for r in allsets.values())
    mean=float(np.mean(runtimes));median=float(np.median(runtimes));p90=float(np.percentile(runtimes,90))
    report=dict(status='feasible_source_and_outer_parent_recovery_but_current_matched_C063_not_yet_available',
        official_322_predictions_used_for_fit=False,other_AI_directories_accessed=False,new_training_started=False,
        Git_source_recovery=recovered['commit'],scientific_19_member_recipe_recovered_from_own_DONE=True,
        missing_recipe_file_can_be_rebuilt_without_new_hyperparameter_selection=True,
        declared_W07_recipe=dict(members=len(recipe['members']),additional_jobs=len(recipe['jobs']),
            roles=recipe['roles'],source_path=str(source),source_sha256=actual_source,
            exact_scientific_source=True,formula=recipe['formula'],calibration=recipe['calibration']),
        member_coefficient_C063=float(recovered['mechanism']['config']['member_coefficient']),
        member_coefficient_from_roles=.15/len(recipe['roles']['base6'])+.5/len(recipe['roles']['top16']),
        own_cached_members_valid=len(existing),own_cached_unique_fit_sets=len(byfit),
        cached_outer_calibrated_parents=cachedcal,exact_current_folds=True,current_fold_details=details,
        unique_planned_raw_fit_sets=len(allsets),reusable_complete_fit_sets=len(reusedsets),
        missing_raw_fit_sets=len(newsets),partial_fit_sets=len(partialsets),missing_W07_member_models=new_member_count,
        canonical_warm_assets=warm_records,
        C063_exact_warm_checkpoint_and_source_binding_available=False,
        canonical_T2_only_is_not_C063_or_W07=True,
        wrapped_recipe_hashes_differ=dict(own_1027=details and cachedcal[0]['parent_recipe_hash'],
            recovered_C063='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2',
            interpretation='Wrapper/data locations and source contracts differ; compare scientific recipe and IDs separately, never claim byte-exact recipe hash.'),
        cost=dict(measured_existing_member_runtime_mean_seconds=mean,median_seconds=median,p90_seconds=p90,
            extrapolated_missing_member_CPU_seconds_using_mean=new_member_count*mean,
            extrapolated_member_only_wall_at_8_workers_seconds=new_member_count*mean/8,
            not_measured_new_fit_runtime=True,
            excludes='Additional canonical small-subset teacher fits, orchestration, I/O, C063 head and query/source compatibility tests; other tasks share CPU.'),
        required_next_steps=[
            'Recover exact warm-initial binding (member index, seed, recipe, checkpoint construction and original source) from historical creator/export metadata; current canonical capsules cannot simply be declared that checkpoint.',
            'Persist a scientific W07_RECIPE reconstructed from the hash-bound own DONE metadata in a new isolated source directory; retain old and Git wrapper identity differences.',
            'Prepare only missing legal own-FIT W07 member fits and their FIT-only calibration/nested row-excluding parent predictions; reuse twelve complete cached fit sets and three exact outer query caches.',
            'Rebind canonical T2 cached fits by actual FIT/query IDs and source manifest; small calibration subsets not already cached require new official-FIT training.',
            'Engineer C063 warm-channel forward and zero-update recovery tests, fixed initial member coefficient and restored W07 composition; frozen query truth must remain absent.',
            'Train the 120-epoch C063 inner protocol with its original seed budget and own-inner checkpoint selection, freeze, then perform blind outer matched refits and strong comparison.'
        ],missing_before_exact_control=['Exact C063 warm-initial binding','Missing nested/calibration W07 fits','C063 current-fold actual trained/refit checkpoint','Source-compatible W07/C063 loader gate'],
        missing_before_deployment=['Private full-training C063 model/export binding; this task only plans a lawful matched local control'],
        controls_should_be_named='C063 source-recovered and lawfully refit current-fold W07 control only AFTER all gates; until then T2 remains T2')
    (ROOT/'MATCHED_C063_CONTROL_PLAN.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'PRIVATE_W07_RECIPE_RECOVERY.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('own_cached_members_valid','own_cached_unique_fit_sets','unique_planned_raw_fit_sets','reusable_complete_fit_sets','missing_raw_fit_sets','missing_W07_member_models','cost')},indent=2))


if __name__=='__main__':main()
