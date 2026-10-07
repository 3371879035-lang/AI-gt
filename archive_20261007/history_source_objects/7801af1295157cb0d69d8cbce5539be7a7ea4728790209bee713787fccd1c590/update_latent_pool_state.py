"""Write concise verified execution state, never scientific reward."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
s=read(R/'runtime/OPEN_FRONTIERS_SNAPSHOT.json'); row=s['actual_engineering']['latent_pool']
result=read(R/'reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json')
diagnostic=read(R/'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json')
assert result['complete_internal_pair'] and result['actual_fit_calls']==4 and not result['outer_scored']
assert row['status']=='ROOT_REVIEWED_AFTER_ZERO_FIT_REPORT_RECOVERY'
value=dict(status=row['status'],latest_utc=now,verified_launcher_alive=row['verified_launcher_alive'],
 arms=row['arms'],source_sha256='89733d92cf2ebcac9ff478f0209376c7e464e21d66e296aa32c63ecd45dfafc4',
 helper_sha256='4625761bb856e9ec1991e8176748f3be357b31be88d38680ce8b84d6ecb8a018',
 frozen_directory='model_dream/frozen_latent_pool_4625761bb856',
 root_freeze_review='reviews/LATENT_POOL_V3_ROOT_FREEZE_REVIEW.json',
 independent_v3_review='reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json',
 independent_v3_blockers=0,root_parent_checks=4678,root_parent_failures=0,
 actual_scientific_scope='One dev0 internal pair; selection and own-refit only; all dev reused; no outer reward',
 expected_calls=4,epoch_cap=720,optimizer_update_cap=23040,automatic_fit_retry=False,
 new_official_gain=False,new_training_candidate_established=False,
 actual_fit_calls=result['actual_fit_calls'],actual_passes=result['total_actual_passes'],optimizer_updates=result['total_optimizer_updates'],
 selected_inner_mae_min={arm:v['selected_inner_mae_min'] for arm,v in result['arms'].items()},
 cold_recovery_new_fits=0,all_eight_same_order_fresh_cold_exact=True,
 root_result_review='reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json',
 meaning='Both early selected checkpoints slightly improve one reused inner partition; later fit improvement accompanies inner deterioration; no outer or official gain')
proposal=dict(status='MODEL_SELECTED_GRAPH_PROPOSAL_TENSOR_AND_ADAPTER_ENGINEERING_PENDING',
 path='model_dream/after_latent_pool_feedback',mechanism='Bounded centered support-label/relative-feature cross moment before common pooled decoder',
 root_science_read=True,actual_fit_calls=0,training_ready=False,official_gain=False,
 capacity_limit='48 gate coefficients active only in treatment; same stored graph does not mean same active capacity',
 model_feedback='Complete latent pair and zero-fit same-row parent-world diagnostic supplied; model may publicly revise or stop')
proposal['generated_tensor_contracts']=dict(checks=23,status='PASS_GENERATED_TENSOR_ONLY',source_sha256='84408fc55507bd4c8339adc58641b0bb47cf84bbe9550365437b6af254e872a9',actual_fit_calls=0,actual_adapter='INDEPENDENT_MODEL_IMPLEMENTATION_IN_PROGRESS')
submission=dict(status='HOLD_FOR_USEFUL_IMPROVEMENT_OR_QUALIFIED_INFORMATION_VALUE',
 user_reported_remaining_today=3,one_opportunity_reserved_for_other_codex=True,
 automatic_upload=False,score_of_IC01_unknown=True,
 reason='User permits waiting for improvement; one reused inner early gain is insufficient to recommend spending another ticket')
for name in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
    v=read(R/name);v['latest_update_utc']=now;v['current_autonomous_research']=value
    v['independent_astra_ultra_audit']['execution_repair_status']='V3_REAL_PILOT_AND_ZERO_FIT_COLD_REPORT_RECOVERY_COMPLETE'
    v['next_model_selected_research']=proposal
    v['submission_decision']=submission
    v['parent_world_descriptive_diagnostic']=dict(status=diagnostic['status'],review='reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json',new_fits=0,causal_cause_established=False,outer_targets_decoded=0)
    if name=='CURRENT_STATE.json':
        v['latent_pool_runtime_repair']=dict(version='v3',status='ROOT_REVIEWED_PILOT_COMPLETE_ZERO_FIT_JSON_RECOVERY',actual_status=row['status'],science_unchanged=True,original_failure_preserved=True)
        v['actual_jobs_running_at_update']=sum(int(a['worker_verified_alive']) for a in row['arms'].values())
        v['resources']=dict(available_gib=s['available_gib'],all_machine_used_cores=s['all_machine_used_cores'],total_cap=20,logical=22,runtime_reserve_gib=5,foreign_processes_untouched=True)
    put(R/name,v)
report=dict(status='CONFIRMED_REPAIRS_AND_UNRESOLVED_SCIENTIFIC_CAUSES',time=now,
 confirmed=['Independent best-relative stopping fixed; historical replay is not measured future saving',
 'Successful stage evidence persisted before subsequent refit/cold diagnostics, with no automatic fit retry',
 'Actual cold child owns kernel execution lock; real stdlib orphan lifecycle test and all eight numerical same-order fresh cold paths passed',
 'Both selected models react to neighbor labels/context on fixed fit-X probes; not an accuracy contribution or literal pipeline-LOO certificate',
 'Both later fit risks fall while inner risks rise; merely extending these recipes is unsupported',
 'Affine support label embedding compresses labels to one weighted mean plus geometry in pool-before-decoder graph'],
 unresolved=['Causal attribution of measured same-row parent prediction changes to size/member/preprocessing/calibration',
 'Accuracy contribution of fit-neighbor information and generalization of early selected checkpoints',
 'Future gain of new centered cross-moment representation versus exact masked control'],
 current=value,next_proposal=proposal,parent_world_diagnostic=diagnostic,
 root_freeze_tool_repairs=dict(scope='Root stdlib schema-reader mistakes before freeze; zero imports/fits/labels; corrected list manifest and failed-list schema',scientific_source_unchanged=True),
 official_target_unknown=True)
put(R/'reviews/LATENT_POOL_LATEST_ROOT_STATE.json',report)
print(json.dumps(dict(status=row['status'],arms=row['arms'],official_gain=False),ensure_ascii=False))
