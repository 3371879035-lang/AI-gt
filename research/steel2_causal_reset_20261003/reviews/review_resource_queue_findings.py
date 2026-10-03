"""Record personally read measured utilization and future engineering scope."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
p=R/'model_dream/resource_scheduling_audit/RESOURCE_SCHEDULING_AUDIT.json'
assert sha(p)=='01911a23acdacedf392d7a7e8e28b095edde53acc7823a040185acc91cc4f29f'
a=read(p);m=a['valid_bounded_measurement'];e=a['actual_pair_evidence']
assert m['elapsed_seconds']<60 and m['logical_cores']==22 and m['current_fit_workers_in_sample']==0
assert e['both_arms_parallel'] and e['four_fit_calls_persisted'] and e['pair_total_optimizer_updates']==650
assert a['invalid_short_window_attempt']['measurement_not_used_for_training_bottleneck']
assert e['active_resume_new_fit_calls']==0
v=dict(status='ROOT_READ_RESOURCE_QUEUE_LIMIT_AND_BOUNDED_MEASUREMENTS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 independent_audit_sha256=sha(p),root_read_real_arm_receipts_and_full_audit_sections=True,
 sampled_after_workers_exited=True,valid_sampling_seconds=m['elapsed_seconds'],whole_cpu_percent_min_mean_max=m['whole_cpu_percent_min_mean_max'],
 available_gib_min_mean_max=m['available_gib_min_mean_max'],logical_cores=22,physical_cores=m['physical_cores'],
 pair_started_concurrently=True,arm_start_gap_seconds=e['arm_start_create_time_difference_seconds'],
 measured_masked_peak_rss_gib=e['arm_summaries']['masked_cross_moment']['REPORT.json']['peak_rss_gib'],
 measured_masked_full_seconds=e['arm_summaries']['masked_cross_moment']['REPORT.json']['seconds'],
 measured_pair_runtime_available_min_gib=e['arm_summaries']['masked_cross_moment']['REPORT.json']['minimum_free_gib'],
 scientific_outcome='Cross-moment4fit70epoch650update pilot completed; no useful verified gain; current recipe stopped',
 measured_cause='No current fit remained when user asked: finite pair is short and no next source-approved independent jobs are ready. Not CPU cap or false serialization.',
 limits=['Post-run sample cannot profile hot-worker continuous utilization',
 'Masked peak RSS only; active runtime peak not retained after zero-fit resume, no invented memory profile',
 'Initial Windows all-process probe exceeded short window173sec, observerCPU; retained but excluded from bounded measurement',
 'Physical/logical heterogeneity means20logicalcore occupancy is not20identical physicalcores'],
 applied=['Current cross_moment added to live monitor, actual phases and original failed launch versus0-fit recovery separated',
 'Two independent autonomous source tasks really running after complete family feedback; root does not choose a finite science menu',
 'Future readiness/coldFIFO engineering model assigned SOURCE+synthetic only; no current frozen helper edit or real dispatch permission'],
 next_engineering='Reviewed ready ledger, dynamic resource reservation and target-free cold queue; test provenance/duplicate/PID reuse/stage-missing/resource trace boundaries before use',
 cpu_authorized_total_cap=20,runtime_memory_reserve_gib=5,pre_numeric_free_gib=5.9,
 no_universal_fixed_worker_count=True,fill_cpu_with_failed_recipe_repeats=False,current_frozen_source_changed=False,
 foreign_processes_untouched=True,new_actual_fit_calls=0,official_gain_established=False)
put(R/'reviews/RESOURCE_QUEUE_ROOT_REVIEW.json',v)
for n in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
 z=read(R/n);z['cpu_utilization_followup'].update(status=v['status'],independent_audit='model_dream/resource_scheduling_audit/RESOURCE_SCHEDULING_AUDIT.json',
  root_review='reviews/RESOURCE_QUEUE_ROOT_REVIEW.json',source_tasks_status='TWO_AGENTS_VERIFIED_RUNNING',
  future_controller_status='SOURCE_IMPLEMENTATION_ASSIGNED_NO_REAL_EXECUTION',future_controller_directory='model_dream/future_readiness_controller')
 put(R/n,z)
print(json.dumps(dict(status=v['status'],postrun_cpu_mean_percent=m['whole_cpu_percent_min_mean_max'][1],future_actual_launch=False)))
