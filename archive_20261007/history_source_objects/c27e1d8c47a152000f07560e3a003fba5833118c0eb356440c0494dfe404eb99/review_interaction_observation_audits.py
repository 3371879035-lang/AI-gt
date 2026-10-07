"""Record root's source-bound historical findings; no fitting or training."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
from controller import read, save

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'20261002_until22'


def main():
    idir = ROOT/'line_mechanism/interaction_depth'
    gdir = ROOT/'line_mechanism/robust_interaction_gp'
    ia = read(idir/'INTERACTION_HISTORY_AUDIT.json')
    ga = read(gdir/'HISTORY_AUDIT.json')
    gr = read(gdir/'ROBUST_STOP_REVIEW.json')
    immutable = {}
    mutable_timepoints = []

    def walk(v):
        if isinstance(v, dict):
            expected = v.get('sha256', v.get('expected'))
            if 'path' in v and isinstance(expected, str):
                path = Path(v['path'])
                if path in (ROOT/'SUPERVISOR.txt', ROOT/'RESEARCH_PLAN.json'):
                    # Coordination records evolve after the audit; historical
                    # digests do not pin today's mutable control state.
                    mutable_timepoints.append(dict(path=str(path), recorded_sha256=expected))
                elif path not in immutable:
                    actual = hashlib.sha256(path.read_bytes()).hexdigest()
                    assert actual == expected, str(path)
                    immutable[path] = expected
                else:
                    assert immutable[path] == expected
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)

    for evidence in (ia, ga, gr):
        walk(evidence)
    assert not ga['binding_issues']
    convergence = []
    for exp in ('E266_TimeLaplaceKernelMAP', 'E267_DualLaplaceKernelMAP',
                'E269_WarmExpertPhysicalLAD'):
        for fold in ('dev0', 'dev1', 'dev2'):
            r = read(OLD/'results'/(exp+'__'+fold+'.json'))
            c = read(r['curves_path'])
            for stage in ('selection', 'refit'):
                for row in c[stage]:
                    if exp.startswith('E269'):
                        traces = [dict(target='Time', trace=row.get('map_trace', []))]
                    else:
                        traces = row.get('laplace_map_traces', [])
                    for trace in traces:
                        if trace.get('trace'):
                            end = trace['trace'][-1]
                            convergence.append(dict(experiment=exp, fold=fold, stage=stage,
                                target=trace.get('target'), converged=end['converged'],
                                iterations=end['iterations'],
                                recorded_objective_units=end['objective_units'],
                                actual_objective_units='standardized physical Time OOF residual LAD'
                                    if exp.startswith('E269') else 'standardized log-target LAD'))
    e269_dev1 = [x for x in convergence if x['experiment'].startswith('E269')
                and x['fold']=='dev1' and x['stage']=='selection']
    assert len(e269_dev1) == 1 and not e269_dev1[0]['converged']
    findings = [
        'Root personally read interaction graph/report/audit and actual TensorANOVA '
        'source, LaplaceKernel ADMM and physical ExpertResidual caller. E250 already '
        'learns CP pair/triple factors; E251 shares masks/main width/training protocol '
        'but lacks those extra parameters. Product interactions and capacity co-vary; '
        'the observed fit/inner gain is not an isolated optimum-order claim.',
        'Two-target separate parameter tensors still share an average-WMAPE epoch '
        'and global gradient clipping. This is not an independent-target selection control. '
        'No old selection checkpoint is serialized; old refit cannot be relabeled selection.',
        'The Gaussian NLL/conditional-mean versus physical L1 objective boundary is real, '
        'but under the assumed symmetric Gaussian model mean equals median. Loss mismatch '
        'alone proves neither heavy tails nor useful robust transfer.',
        'Actual E266/E267 already use typed order3 rough-input kernel geometry with '
        'log-target LAD latent MAP; fit risk improves and all three reused folds lose '
        'to matched Gaussian controls. Their actual ADMM termination is stored here. '
        'MAP is a penalized function estimate, not a full predictive Bayesian median.',
        'E269 already fits physical Time OOF residual kernel LAD. Its local control '
        'deltas are+0.0002009609/-0.0000222520/-0.0008352845, without consistent benefit. '
        'Its dev1 selection stops at200 without ADMM convergence; that approximate '
        'output is not evidence for the converged optimum of the same objective.',
        'E269 reuses a helper whose trace unit label says log-target; the actual caller '
        'passes standardized physical Time OOF residuals. Preserve old bytes and add '
        'a correction overlay. No old source, curve, result or prediction is modified.',
        'Student-t functional kernels have actual completed foreign-task records. '
        'The decoded-physical-WMAPE branch is only source coverage in this bounded audit, '
        'not a claimed completed experiment. Different task protocols are not pooled '
        'as independent replication; three foreign outer records have no query metrics.',
        'The exact E255 raw RBF/identity physical-LAD cross-product cell remains untested '
        'in this bounded audit; this is not proof of a new robust mechanism or a gain. '
        'Stop an ordinary robust-loss recipe rather than repeat a tested loss under new naming.',
        'One exact same-refit E250 frozen-CP-head forensic tool is authorized for source '
        'and synthetic contracts only. Real-data diagnostic requires subsequent root source '
        'review and available CPU/RAM; it is not a candidate, worker, formal source freeze '
        'or new training. No basis/order/rank/penalty/seed change is authorized.'
    ]
    report = dict(time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_REVIEWED_INTERACTION_AND_ROBUST_HISTORY_REPEAT_RECIPES_STOPPED',
        verified_immutable_path_bindings=len(immutable),
        mutable_coordination_timepoints_not_revalidated=mutable_timepoints,
        interaction_report_sha256=hashlib.sha256((idir/'INTERACTION_HISTORY_AUDIT.json').read_bytes()).hexdigest(),
        robust_report_sha256=hashlib.sha256((gdir/'ROBUST_STOP_REVIEW.json').read_bytes()).hexdigest(),
        robust_history_sha256=hashlib.sha256((gdir/'HISTORY_AUDIT.json').read_bytes()).hexdigest(),
        interaction_completed_modern_records=len(ia['records']),
        interaction_old_spline_records=len(ia['old_spline_records']),
        robust_completed_records=gr['completed_bound_records'],
        root_personally_read_source_and_evidence=True, findings=findings,
        robust_matched_contrasts=gr['matched_contrasts'], actual_ADMM_termination=convergence,
        model_jobs_added=0, new_candidate=False, local_only=True,
        official_feedback_used_for_fitting_calibration_reward=False,
        actual_query_targets_accessed_by_root_or_new_audits=False,
        source_ready_for_new_formal_training=False)
    save(ROOT/'reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json', report)
    corrections = read(ROOT/'METADATA_CORRECTIONS.json')
    if not any(x.get('experiments')=='E269_WarmExpertPhysicalLAD' for x in corrections['corrections']):
        corrections['corrections'].append(dict(experiments='E269_WarmExpertPhysicalLAD',
            field='map_trace.objective_units',
            recorded='standardized log-target regularized LAD, not physical WMAPE',
            correct_interpretation='standardized physical Time OOF residual regularized LAD; '
                'helper log-unit label is inaccurate for this caller. dev1 selection ADMM200 '
                'is not converged; do not describe its result as the certified objective optimum.',
            source_review='reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json',
            old_sources_curves_predictions_modified=False))
    save(ROOT/'METADATA_CORRECTIONS.json', corrections)
    plan = read(ROOT/'RESEARCH_PLAN.json')
    plan['latest_causal_followup'] = dict(
        status='EXACT_SAME_REFIT_CP_HEAD_FORENSIC_SOURCE_PREPARATION_NOT_TRAINING',
        directory='line_mechanism/interaction_depth/head_forensic',
        root_approved_scope='source and synthetic contracts only, resource gated; '
            'actual fit diagnostic requires root source review',
        formal_training_started=False, real_data_diagnostic_executed=False,
        no_new_basis_order_rank_penalty=True, previous_audits_complete=True,
        causal_root_review='reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json',
        new_candidate=False)
    plan['current_structural_depth'] = (
        '88 formal jobs completed/reviewed, no new candidate. Root source-bound reviews '
        'stop repeat additive, interaction-graph and generic robust-loss recipes. '
        'Exact same-refit CP-head forensic source is being prepared; contracts require '
        'available RAM>=5.9GB and CPU reserve. No new actual fitting or training starts '
        'before root reads the source and resources permit.')
    plan['interaction_and_observation_feedback'] = findings
    save(ROOT/'RESEARCH_PLAN.json', plan)
    p = ROOT/'SUPERVISOR.txt'
    lines = p.read_text('utf-8').splitlines()
    lines.insert(1, datetime.now().strftime('%Y-%m-%d %H:%M') +
        '最新历史覆盖：88正式job无新增，root已读interaction/robust两实际审计及原CP/Laplace/helper caller，'
        'immutable路径重新绑定，审计启动时SUPERVISOR/PLAN旧hash作为历史时点不冒称当前。'
        '旧E250已学CP pair/triple，E266/E267已有log LAD typed kernel MAP且三fold劣Gaussian；'
        'E269已做physical OOF residual LAD，普通换loss配方STOP。'
        'E269 helper的trace log单位错误已METADATA_CORRECTIONS overlay，不改旧字节；'
        'dev1 selection ADMM200未收敛不能作已收敛optimum证据。'
        'interaction_learning_audit正在interaction_depth/head_forensic仅实现同原E250 refit CP basis'
        '精确头取证源与必要synthetic contracts，先重放旧模型/严格同refit行/真实物理单位，'
        '不能称旧selection checkpoint；不得新增basis/order/rank/penalty。'
        '当前resource约5.86GB/16.6核，先一次检查≥5.9GB和2核余量才运行tests，'
        '不足就DEFERRED_RESOURCE不等待/不抢其他AI。root亲读新source后才执行real fit取证，'
        '这不是模型候选或formalworker/freeze训练。robust_interaction_gp_audit已完成不重叫；'
        '工作中interaction代理不重复唤醒。root报告reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json。')
    p.write_text('\n'.join(lines)+'\n','utf-8')
    print(dict(immutable_bindings=len(immutable),
               mutable_audit_timepoints=len(mutable_timepoints),
               source_only_next_step=True, new_formal_jobs=0,
               nonconverged_stages=[x for x in convergence if not x['converged']]))


if __name__ == '__main__':
    main()
