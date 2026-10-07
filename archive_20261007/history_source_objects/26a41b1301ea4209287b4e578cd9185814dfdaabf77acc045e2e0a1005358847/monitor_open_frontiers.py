"""Read-only process/artifact monitor for model-selected actual engineering."""
from pathlib import Path
import sys,os,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
import psutil
CASES={
 'input_deformation':('model_dream/open_frontier_A/actual_engineering/COMPACT.json','reviews/INPUT_DEFORMATION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'input_deformation_recovery':('model_dream/open_frontier_A/reporting_repair/COMPACT.json','reviews/INPUT_DEFORMATION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'physical_curvature':('model_dream/open_frontier_C/actual_engineering/COMPACT.json','reviews/PHYSICAL_CURVATURE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'hodge_potential':('model_dream/open_frontier_B/actual_engineering/COMPACT/PAIRED.json','reviews/HODGE_POTENTIAL_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'local_rfm':('model_dream/open_source_rfm/actual_engineering/COMPACT.json','reviews/LOCAL_RFM_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'forest_cascade':('model_dream/after_local_rfm_feedback/actual_engineering/COMPACT.json','reviews/FOREST_CASCADE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'leaf_competition':('model_dream/after_hodge_feedback/actual_engineering/COMPACT/PAIRED.json','reviews/LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'privileged_distillation':('model_dream/after_forest_cascade_feedback/actual_engineering/COMPACT.json','reviews/PRIVILEGED_DISTILLATION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'adaptive_hinge':('model_dream/after_leaf_competition_feedback/actual_engineering/COMPACT/PAIRED.json','reviews/ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'symbolic_topology':('model_dream/after_privileged_distillation_feedback/actual_engineering/COMPACT.json','reviews/SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'cubic_edge_function':('model_dream/after_symbolic_topology_feedback/actual_engineering/COMPACT.json','reviews/CUBIC_EDGE_FUNCTION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'corruption_origin':('model_dream/after_hinge_broader_search/actual_engineering/COMPACT/PAIRED.json','reviews/CORRUPTION_ORIGIN_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'cross_target_exchange':('model_dream/target_balance_frontier/actual_engineering/COMPACT.json','reviews/CROSS_TARGET_EXCHANGE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'adaptive_knot_depth':('model_dream/after_cubic_depth_feedback/actual_engineering/COMPACT.json','reviews/ADAPTIVE_KNOT_DEPTH_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'function_train':('model_dream/after_corruption_diagnostic_feedback/actual_engineering/COMPACT/PAIRED.json','reviews/FUNCTION_TRAIN_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'bayesian_partition':('model_dream/after_cross_target_exchange_feedback/actual_engineering/COMPACT.json','reviews/BAYESIAN_PARTITION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'whole_function_groupsort':('model_dream/frozen_groupsort_cfd12fb922d3/actual_engineering/COMPACT.json','reviews/WHOLE_FUNCTION_GROUPSORT_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'posterior_migration':('model_dream/frozen_cherry_2cc1982f1267/actual_engineering/COMPACT.json','reviews/POSTERIOR_MIGRATION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'function_train_cold_recovery':('model_dream/after_corruption_diagnostic_feedback/cold_evidence_recovery/REPORT.json','reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_REVIEW.json'),
 'function_train_transitions':('model_dream/after_corruption_diagnostic_feedback/frozen_unstarted_transitions_engineering_8addbbd965b2/PRIVATE/transitions/PARTIAL_FIT_STATUS.json','reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_REVIEW.json'),
 'function_train_roworder_forensic':('reviews/function_train_roworder_forensic/ACTUAL/REPORT.json','reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_REVIEW.json'),
 'information_candidate':('releases/information_candidate/FINAL_REVIEW.json','releases/information_candidate/FINAL_REVIEW.json'),
 'latent_pool':('model_dream/frozen_latent_pool_4625761bb856/adapter/PAIR_REPORT.json','reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'parent_world_diagnostic':('model_dream/parent_world_causal_diagnostic/actual_caller/COMPLETE.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json'),
 'cross_moment':('model_dream/frozen_cross_moment_fccea6af28bc/adapter/PAIR_REPORT.json','reviews/CROSS_MOMENT_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'physical_companion':('model_dream/frozen_physical_companion_76c9c22153a6/adapter/PAIR_REPORT.json','reviews/PHYSICAL_COMPANION_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'parent_interval':('model_dream/frozen_parent_interval_cd1ee4848593/actual_engineering/PAIR_REPORT.json','reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'companion_fixed26':('model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering/PAIR_REPORT.json','reviews/PHYSICAL_COMPANION_FIXED26_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'fishr':('model_dream/frozen_fishr_77115b2b12ff/runtime_v2/PAIR_REPORT.json','reviews/FISHR_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'control12':('model_dream/frozen_control12_92ccc48c3b83/actual_engineering/PAIR_REPORT.json','reviews/CONTROL12_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'iron_lattice':('model_dream/frozen_iron_lattice_5375cf9802dc/actual_engineering/PAIR_REPORT.json','reviews/IRON_LATTICE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'metabalance':('model_dream/frozen_metabalance_baf3cf927ab2/runtime_v2/PAIR_REPORT.json','reviews/METABALANCE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'episodic':('model_dream/frozen_episodic_94131dfff7a6/actual_engineering/PAIR_REPORT.json','reviews/EPISODIC_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'episodic_fixed12':('model_dream/frozen_episodic_fixed12_4c1e4625c7a9/actual_engineering/PAIR_REPORT.json','reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 'stable_x':('model_dream/frozen_stablex_0422a20bf38d/actual_engineering/PAIR_REPORT.json','reviews/STABLE_X_ROOT_ENGINEERING_RESULT_REVIEW.json')}
def identity(record):
    if not record.get('pid'):return False
    try:
        q=psutil.Process(record['pid'])
        return abs(q.create_time()-record['create_time'])<1e-5 and os.path.normcase(q.exe())==os.path.normcase(record.get('exe') or record['executable']) and q.cmdline()==record['cmdline']
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False
def snapshot():
    rows={}
    for name,(compact,review) in CASES.items():
        receipt_name='STABLE_X' if name=='stable_x' else name
        r=read(ROOT/'runtime'/(receipt_name+'_ACTUAL_PROCESS.json'),{});alive=identity(r);c=read(ROOT/compact,{})
        valid=bool(c) and c.get('status') not in ('INCOMPLETE','FAIL_CLOSED_NO_OUTER_SCORE','FAIL_CLOSED_NO_RETRY','PARTIAL_PRESERVED_NO_RETRY','DEFERRED_RESOURCE')
        children=[]
        if alive:
            for q in psutil.Process(r['pid']).children(recursive=True):
                try:children.append(dict(pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),rss_gib=q.memory_info().rss/2**30))
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        status='RUNNING' if alive else ('ROOT_REVIEWED' if valid and (ROOT/review).exists() else ('COMPLETED_PENDING_ROOT_REVIEW' if valid else ('EXITED_REQUIRES_DIAGNOSIS' if r.get('pid') else r.get('status','NOT_STARTED'))))
        if name=='input_deformation' and (ROOT/'model_dream/open_frontier_A/reporting_repair/COMPACT.json').exists():status='OLD_REPORTING_FAILURE_PRESERVED_RECOVERY_SEPARATE'
        if name=='function_train_transitions' and not alive and (ROOT/review).exists():status='TWO_FITS_RECOVERED_ROW_ORDER_COMPATIBILITY_PAIR_INCOMPLETE'
        if name=='information_candidate' and not alive and valid:status='MANUAL_INFORMATION_PACKAGE_READY_SCORE_UNKNOWN'
        if name=='stable_x' and not alive and c.get('status')=='INCOMPLETE_OR_DEFERRED_NO_RETRAIN' and not c.get('results') and not c.get('persisted_fit_reports'):status='RESOURCE_DEFERRED_ZERO_FITS_TWO_UNSTARTED_ARMS'
        rows[name]=dict(status=status,verified_launcher_alive=alive,launcher=r,children=children,compact_path=compact,compact_status=c.get('status'),compact_sha256=sha(ROOT/compact) if c else None,root_review=review if (ROOT/review).exists() else None,outer_scored=False)
        if name in ('latent_pool','cross_moment','physical_companion','parent_interval','companion_fixed26','fishr','control12','iron_lattice','metabalance','episodic','episodic_fixed12'):
            home=Path(ROOT/compact).parent
            arms={}
            arm_names={'latent_pool':('decode_then_pool','pool_then_decode'),'cross_moment':('masked_cross_moment','active_cross_moment'),'physical_companion':('detached_companion','shared_companion'),'parent_interval':('nominal','interval'),'companion_fixed26':('detached_companion','shared_companion'),'fishr':('detached','aligned'),'control12':('parent0','control12'),'iron_lattice':('free','ordered'),'metabalance':('raw_shared','metabalance_shared'),'episodic':('unadapted','adapted'),'episodic_fixed12':('parent0','unadapted12')}[name]
            for arm in arm_names:
                d=home/'PRIVATE'/arm; start=read(d/'START.json',{})
                rec={**start,'exe':start.get('executable')}
                fit=read(d/'FIT_COMPLETE.json',{}); report=read(d/'REPORT.json',{}); failure=read(d/'FAILURE.json',{})
                arms[arm]=dict(worker_verified_alive=identity(rec),selection_persisted=(d/'selection_PERSISTED.json').exists(),
                    refit_persisted=(d/'refit_PERSISTED.json').exists(),fit_complete=bool(fit),report_status=report.get('status'),
                    failure_phase=failure.get('phase'),failure_status=failure.get('status'),selected_epochs=fit.get('selected_settings',{}).get('epochs'),
                    actual_passes=fit.get('actual_passes'),optimizer_updates=fit.get('optimizer_updates'),actual_LPs=fit.get('actual_LPs'),actual_fit_calls=fit.get('actual_fit_calls'))
            rows[name]['arms']=arms
            if any(a['worker_verified_alive'] for a in arms.values()) and not alive: rows[name]['status']='OWNED_ARM_RUNNING_LAUNCHER_EXITED'
            if not alive and c.get('status')=='INCOMPLETE_OR_DEFERRED_NO_RETRAIN': rows[name]['status']='PERSISTED_PAIR_REQUIRES_PHASE_DIAGNOSIS_NO_RETRAIN'
            if not alive and all(a['report_status'] in ('COMPLETE_AFTER_ZERO_FIT_COLD_RESUME','COMPLETE_INTERNAL_PAIR_ARM_LOCAL_ONLY') for a in arms.values()) and (ROOT/review).exists():
                rows[name]['status']={'latent_pool':'ROOT_REVIEWED_AFTER_ZERO_FIT_REPORT_RECOVERY','cross_moment':'ROOT_REVIEWED_COMPLETE_AFTER_ONE_ZERO_FIT_COLD_RECOVERY','physical_companion':'ROOT_REVIEWED_COMPLETE_FIT_EXIT_THEN_ZERO_FIT_COLD','parent_interval':'ROOT_REVIEWED_COMPLETE_EIGHT_COLD_STATES','companion_fixed26':'ROOT_REVIEWED_COMPLETE_FIXED26_REPLICATION','fishr':'ROOT_REVIEWED_COMPLETE_FISHR_INTERNAL_PAIR','control12':'ROOT_REVIEWED_COMPLETE_CONTROL12_FIXED_PREFIX_REPLICATION','iron_lattice':'ROOT_REVIEWED_COMPLETE_IRON_LATTICE','metabalance':'ROOT_REVIEWED_COMPLETE_METABALANCE','episodic':'ROOT_REVIEWED_COMPLETE_EPISODIC','episodic_fixed12':'ROOT_REVIEWED_COMPLETE_LOCKED_EPISODIC12'}[name]
                rows[name]['original_launcher_report_preserved_status']=c.get('status')
    v=dict(time=now(),formal_jobs=read(ROOT/'SNAPSHOT.json',{}).get('counts'),actual_engineering=rows,all_machine_used_cores=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count(),available_gib=psutil.virtual_memory().available/2**30,logical_cores=psutil.cpu_count(),allowed_total_core_cap=20,memory_reserve_gib=5,foreign_processes_untouched=True,new_official_gain=False,new_candidate_packages=int((ROOT/'releases/information_candidate/FINAL_REVIEW.json').exists()))
    put(ROOT/'runtime/OPEN_FRONTIERS_SNAPSHOT.json',v);return v
if __name__=='__main__':
    v=snapshot();print(json.dumps(dict(time=v['time'],used_cores=v['all_machine_used_cores'],available_gib=v['available_gib'],actual={k:dict(status=x['status'],children=len(x['children'])) for k,x in v['actual_engineering'].items()}),ensure_ascii=False))
