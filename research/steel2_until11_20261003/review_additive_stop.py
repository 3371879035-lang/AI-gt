"""Bind and record the fit-contained diagnostic after Codex's source review."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
from controller import read, save

ROOT = Path(__file__).resolve().parent
HERE = ROOT / 'line_mechanism/independent_additive'


def main():
    report = read(HERE / 'ADDITIVE_STOP_REVIEW.json')
    history = read(HERE / 'HISTORY_AUDIT.json')
    diagnostic = read(HERE / 'CONVEX_GAP_DIAGNOSTIC.json')
    tests = read(HERE / 'DIAGNOSTIC_TESTS.json')
    bindings = {}

    def walk(v):
        if isinstance(v, dict):
            if 'path' in v and 'sha256' in v:
                path = Path(v['path'])
                expected = v['sha256']
                if path in bindings:
                    assert bindings[path] == expected
                else:
                    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, str(path)
                    bindings[path] = expected
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)

    for evidence in (report, history, diagnostic):
        walk(evidence)
    assert report['status'] == 'STOP_NO_SUPPORTED_NEW_ADDITIVE_CANDIDATE'
    assert tests['status'] == 'PASS' and tests['tests'] == 4
    assert not report['formal_training_started'] and not diagnostic['query_label_access']
    for c in diagnostic['certificates']:
        s = c['full_fit_certificate']
        assert s['normalized_primal_dual_gap'] < 1e-10
        assert s['max_constraint_violation'] < 1e-9
        assert s['design_reconstruction_max'] < 1e-10
        assert s['backmap_prediction_max'] < 1e-6
        assert c['RBF_OOF_gain_vs_linear'] < 0
    findings = [
        'Root personally read the actual diagnostic, audit, tests and old EdgeLayer/Preprocessor source. '
        'E212 composition=False retains raw Linear and fixed nine-RBF per input coordinate; '
        'E251 is an already completed learned per-field GELU additive model.',
        'The current selection-fit LP certifies only the ideal real-coefficient convex readout '
        'in that fixed observed-field function space: Time MAE7.05854/7.03383, not arbitrary '
        'learned additive functions and not an irreducible-noise bound.',
        'Numerical rank reduction uses only the LAPACK machine-precision threshold and reconstructs '
        'the actual design within2.6e-14. Original-design predictions backmap within9.5e-8; '
        'the retained tiny singular directions yield coefficient norms1.43e8/1.89e8. '
        'This ideal double-precision readout is not an old float32 executable checkpoint reproduction.',
        'Nominal onehot RBFs are equivalent to offsets over observed fit categories. '
        'Unseen-category extension is unidentifiable; setting its diagnostic offset to zero '
        'does not prove equivalence of every historical off-support serving function.',
        'Fit-contained half-CV RBF MAE12.22820/12.27230 is worse than same-solver linear '
        '11.84222/12.21800. Every half refits preprocessing and LP from its own fit, and '
        'root inner/outer query labels are not indexed. These small overlapping historical '
        'development worlds are not independent replication or official evaluations.',
        'Old E212 final refit MAE and current selection-fit LP have different row boundaries; '
        'no matched old optimizer improvement number is invented. The first uncertified '
        'raw LP failure is preserved rather than counted as a converged certificate.',
        'The pure-additive followup is stopped; neither raw bypass nor replacing its optimizer '
        'alone is enough supported novelty. Historical E250 versus E251 improves fit and '
        'inner when pair/triple products and capacity are added; interaction-only causality '
        'is not isolated. A bounded audit of those actual graph/curve differences is now pending, '
        'with no new source approved, worker, freeze or formal training.'
    ]
    root_report = dict(
        time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_REVIEWED_FIT_CONTAINED_ADDITIVE_DIAGNOSTIC_STOP',
        verified_unique_path_bindings=len(bindings),
        report_sha256=hashlib.sha256((HERE/'ADDITIVE_STOP_REVIEW.json').read_bytes()).hexdigest(),
        historical_source_count=len(history['sources']),
        historical_completed_result_count=len(history['records']),
        diagnostic_engineering_tests=4,
        root_personally_read_source_and_report=True,
        findings=findings,
        local_only=True, root_query_labels_accessed_by_diagnostic=False,
        new_formal_job_count=0, new_candidate=False,
        policy_numeric_reward_from_diagnostic=False,
        diagnostic_not_a_W07_matched_model_comparison=True)
    save(ROOT/'reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json', root_report)
    save(ROOT/'proposals/ADDITIVE_FOLLOWUP_STOP.json', dict(
        status='STOP_UNSUPPORTED_PURE_ADDITIVE_FOLLOWUP',
        cause_review='reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json',
        implementation_started=False, formal_training_started=False,
        candidate=False,
        next_audit='line_mechanism/interaction_depth',
        next_audit_is_not_training=True))
    plan = read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth'] = (
        '88 formal jobs fully completed and reviewed; no new candidate. '
        'Dense B13 recipe and pure-additive followup retired. '
        'Root verified the fit-contained fixed-basis LAD diagnostic and old source boundaries. '
        'One audit of historical E250/E251 interaction-learning versus current fixed surfaces '
        'is pending; no new formal source/worker/freeze approved.')
    plan['additive_diagnostic_feedback'] = findings
    plan['latest_causal_followup'] = dict(
        status='INTERACTION_LEARNING_HISTORY_AND_ROOT_CAUSE_AUDIT_PENDING',
        formal_training_started=False, new_candidate=False,
        completed_diagnostic_review='reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json',
        previous_failed_formal_review='reviews/B13_DATAAWARE_ROOT_RESULT_REVIEW.json',
        directory='line_mechanism/interaction_depth',
        proposer='Codex after personally reading actual controls and fit-contained diagnosis',
        old_learned_additive_and_fixed_hinge_coverage_recognized=True,
        fixed_parameter_or_seed_search=False)
    save(ROOT/'RESEARCH_PLAN.json', plan)
    p = ROOT/'SUPERVISOR.txt'
    lines = p.read_text('utf-8').splitlines()
    lines.insert(1, datetime.now().strftime('%Y-%m-%d %H:%M') +
        '最新诊断覆盖：88正式job仍全审阅、无在训/queue、无新候选，controller健康。'
        'root亲读additive审计/LP/tests与旧EdgeLayer/Preprocessor，历史11源码/62结果绑定已核验。'
        '当前selection-fit固定E212基函数凸LAD最优TimeMAE7.05854/7.03383；'
        'halfCV RBF12.2282/12.2723劣于同solver线性11.8422/12.2180，'
        '保留未经条件化LP失败与极大系数病态证据。仅固定基函数实系数readout证书，'
        '不是任意additive表达下界、噪声下界、旧float32 checkpoint重现或新候选；'
        '旧refit与新selection-fit不同边界不冒称优化改善。pure additive后续STOP。'
        'interaction_learning_audit正在line_mechanism/interaction_depth只审计旧E250/E251真实graph/curves'
        '与B01/B03固定surface：E250加入pair/triple及容量后fit/inner明显改善，'
        '不单独证明交互因果优越。至多提出一条有根因/控制的实质方案，仍未实现/冻结/正式训练。'
        '该代理工作中不重复唤醒；mechanism_depth_models additive已完成不重叫。'
        'root审阅报告reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json；全部边界继续有效。')
    p.write_text('\n'.join(lines)+'\n', 'utf-8')
    print(dict(verified_bindings=len(bindings),
               diagnostic_status=root_report['status'], new_formal_jobs=0, new_candidate=False))


if __name__ == '__main__':
    main()
