"""Root causal review and explicit engineering gate before a fixed CP pilot."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import ast
from freeze_batch import freeze

ROOT=Path(__file__).resolve().parent
DEPTH=ROOT/'line_mechanism/interaction_depth'
HERE=DEPTH/'profiled_cp'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')

def main():
    test=read(HERE/'TEST_REPORT.json');smoke=read(HERE/'WORKER_SMOKE.json')
    if test['status']!='PASS_SYNTHETIC' or test['tests_passed']!=10:
        raise AssertionError('New synthetic gates incomplete')
    if smoke['status']!='PASS_BOUNDED_ACTUAL_WORKER_ENGINEERING' or len(smoke['smokes'])!=3:
        raise AssertionError('Actual worker gates incomplete')
    for evidence in (test,smoke):
        for name,h in evidence['source_hashes'].items():
            if sha(HERE/name)!=h:raise AssertionError('Passed source changed: '+name)
    if smoke['worker_sha256']!=sha(ROOT/'worker_template.py'):
        raise AssertionError('Worker boundary changed')
    for s in smoke['smokes']:
        if not s['cold_process_bitwise_equal'] or s['outer_labels_passed_to_refit']:
            raise AssertionError('Cold load or fit boundary failed')
        for key in ('selection_curves','refit_curves'):
            for row in s[key]:
                if row.get('accepted') and not row['raw_profile_after']<row['raw_profile_before']:
                    raise AssertionError('Unaccepted profile risk direction')
    independent=read(HERE/'review/SOURCE_REVIEW.json')
    if independent['blocking_issues']:raise AssertionError('Independent blocking review')
    forensic=read(DEPTH/'head_forensic/REAL_FORENSIC_REPORT.json')
    if forensic['status']!='OLD_REFIT_FORENSIC_COMPLETE' or len(forensic['worlds'])!=2:
        raise AssertionError('Causal fit diagnostic incomplete')
    fit_evidence=[]
    for world in forensic['worlds']:
        if any(world['metric_replay_errors']['scalars'].values()) or world['metric_replay_errors']['MAE_max']:
            raise AssertionError('Original model replay differs')
        for t in world['targets']:
            if not t['certificate']['success'] or not t['old_torch32_graph_new_head_serving']['finite']:
                raise AssertionError('Forensic numerical evidence invalid')
        t=world['targets'][1]
        fit_evidence.append(dict(fold=world['fold'],old_refit_TimeMAE=t['old_original_torch32_MAE'],
          fixed_basis_optimal_TimeMAE=t['certificate']['fit_physical_MAE'],
          old_head_L2=t['old_head_L2'],unbounded_head_L2=t['certificate']['normalized_head_coefficient_L2'],
          old_model_sha256=world['model']['sha256'],whole_refit_replay_exact=True,
          fit_only_not_generalization=True))
    for p in HERE.glob('*.py'):ast.parse(p.read_text('utf-8'))
    names=('profiled_cp_lad.py','bounded_lad.py','tensor_anova.py','model_common.py')
    source_files={n:sha(HERE/n) for n in names}
    now=datetime.now(timezone.utc).isoformat()
    review=dict(time=now,status='ROOT_APPROVED_FIXED_PROTOCOL_CP_OPTIMIZATION_PILOT',
      source_files=source_files,synthetic_tests=10,actual_worker_smokes=3,
      tests_sha256=sha(HERE/'TEST_REPORT.json'),smoke_sha256=sha(HERE/'WORKER_SMOKE.json'),
      independent_review_sha256=sha(HERE/'review/SOURCE_REVIEW.json'),
      independent_review_scope='Pre-final metadata/API guard revision; root read and resolved the recorded findings, final source tests and actual smoke rerun.',
      resolved_findings=['Requested budget, actual attempted/accepted refit steps and fit-only stagnation recorded separately.',
                         'Selected budget validated by arm and frozen maximum before refit.',
                         'Original CP architecture/config override prohibited.',
                         'Explicit same-design native-head dominance and feasibility verified in caller.'],
      fit_forensic_source_sha256=sha(DEPTH/'head_forensic/REAL_FORENSIC_REPORT.json'),fit_diagnostic=fit_evidence,
      causal_intervention='Existing CP graph with an exact physical-LAD readout constrained to the fit-derived warm-head raw-coordinate L1 budget. Matched frozen-head control precedes optimally-profiled basis descent with actual objective acceptance.',
      old_architecture_not_new=True,old_checkpoint_for_new_training=False,
      training_boundary='Every selection and refit stage random-initializes on its actual fit rows. Query labels only select profile checkpoint internally; no query target enters warm training or LP/body update.',
      fixed_pilot=dict(warm_epochs=40,max_profile_steps=8,max_body_radius=.1,backtracks=5,seed=261003),
      scientific_limits=['Same old CP function class, no full Dream-RSI/RRSI reproduction.',
        'Unbounded forensic improvement is fit-only and changes implicit regularization; original AdamW was not solving an unregularized full-batch convex head.',
        'Bounded protocol adds explicit regularization, so its effects are not merely greater numerical precision.',
        'Budget is fit-label-derived through the warm head, fixed before profiling, and not chosen from query/official feedback.',
        'Budget includes unused masked coordinates and therefore is not an intrinsic function norm or a bound on body complexity.',
        'Internal checkpoint opportunities and compute differ between arms; root must read actual endpoint and selected-checkpoint curves.',
        'All development folds already reused; no new holdout claim and no official benefit before user testing.'],
      official_scores_used=False,new_candidate=False)
    save(ROOT/'reviews/B14_PROFILED_CP_ROOT_ENGINEERING_REVIEW.json',review)
    # Preserve and qualify the format failure; complete status takes precedence.
    forensic_dir=DEPTH/'head_forensic'
    save(forensic_dir/'REAL_FORENSIC_STATUS.json',dict(status='COMPLETE_AFTER_F_ORDER_HEADER_REPAIR',
      report='REAL_FORENSIC_REPORT.json',report_sha256=sha(forensic_dir/'REAL_FORENSIC_REPORT.json'),
      original_failure_preserved='versions/v1_c_order_adapter/REAL_FORENSIC_STATUS.json',
      optimization_only=True,new_candidate=False))
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth']='88 completed formal jobs reviewed. Exact same-refit CP-head diagnostic completed with original metrics exactly replayed: Time fit MAE decreases 4.55 to4.19 and4.43 to4.11, but unbounded coefficients grow30-65x; this is not generalization. New same-CP bounded profiled-head/body pilot passed10 synthetic tests and3 real worker/cold-load smokes; freeze/queue is the next explicit operation.'
    plan['latest_causal_followup']=dict(status=review['status'],directory='line_mechanism/interaction_depth/profiled_cp',
      root_review='reviews/B14_PROFILED_CP_ROOT_ENGINEERING_REVIEW.json',source_files=source_files,
      real_forensic_complete=True,formal_training_started=False,new_candidate=False)
    save(ROOT/'RESEARCH_PLAN.json',plan)
    arms=[('CPJ0_NativeWarmControl','native',None),('CPJ1_BoundedHeadControl','profile_head','CPJ0_NativeWarmControl'),
          ('CPJ2_ProfiledBasisBody','profile_body','CPJ1_BoundedHeadControl')]
    configs=dict(warm_epochs=40,max_profile_steps=8,max_body_radius=.1,backtracks=5,
      lp_time_limit=45.,n_bins=8,field_hidden=16,rank=8,interaction_order=3,
      target_schema='time_recipe',target_mode='direct',lr=.003,weight_decay=.0003,batch_size=128)
    candidates=[dict(experiment_id=eid,module='profiled_cp_lad.py',config={**configs,'arm':arm},
      family='physical_LAD_profiled_CP_body',exact_control=control,research_parent='E250 learned CP function and same-refit head optimization diagnostic, no old weights transferred',
      order=1300+i,estimated_seconds=900,
      causal_change=review['causal_intervention']) for i,(eid,arm,control) in enumerate(arms)]
    freeze(candidates,{n:HERE/n for n in names},'B14_same_CP_bounded_variable_projection','structural_child')
    save(ROOT/'reviews/CP_HEAD_FORENSIC_RESULT_ROOT_REVIEW.json',dict(time=now,
      status='ROOT_READ_EXACT_REFIT_DIAGNOSTIC_NOT_GENERALIZATION',fit_diagnostic=fit_evidence,
      source_hash=read(forensic_dir/'SOURCE_PLAN.json')['tool_source_hash'],
      next_protocol='B14 bounded-head neutral versus profiled body under identical budget',
      original_labels_only=True,original_metrics_exact=True,new_candidate=False))
    beijing=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    supervisor=ROOT/'SUPERVISOR.txt';lines=supervisor.read_text('utf-8').splitlines()
    text=(beijing+'最新覆盖：旧CP-head取证完成，原refit metrics逐数值完全重放，Time仅fitMAE4.54793→4.18600/'+
      '4.42523→4.11261，但头L2从3.53/3.72升227.9/120.0，非泛化/候选。F-order读取问题修复并保留v1失败。'+
      'root新B14同旧CP图原始warm-head L1预算约束的physical LAD variable projection，10合成+3实际worker selection/refit独立cold-load通过，'+
      '初版独立只读review0阻断，root已修selectedbudget范围/实际attempted&accepted元数据/固定graphguard/nativehead优势检查并重验。'+
      '正式3臂(native/frozen boundedhead/profiled basis)各dev0/dev1六job已独立freeze排队，合法currentfit随机warm40、profile最多8，'+
      'Iron同fold父保留、Time不用父、原旧weights不进入新的selection/refit。实际训练状态以snapshot为准，不把freeze叫已完成或收益。'+
      '每步完整重解同目标并接受真实fit下降，query仅internal选epoch；预算fit-derived含masked unused坐标，非函数复杂度界，'+
      'epoch是选中profile步预算，actual尝试/接受/fit-only stop必须另读。两新代理已完成，不重复同任务唤醒。报告reviews/B14_PROFILED_CP_ROOT_ENGINEERING_REVIEW.json。')
    supervisor.write_text('\n'.join(lines[:1]+[text]+lines[1:])+'\n','utf-8')

if __name__=='__main__':main()
