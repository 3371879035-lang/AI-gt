"""Honest proposal state: two historical audits, no queued or trained models."""
from pathlib import Path
from datetime import datetime, timezone
from controller import read, save

ROOT = Path(__file__).resolve().parent


def main():
    audits = [dict(
        task='interaction_learning_audit', directory='line_mechanism/interaction_depth',
        status='SOURCE_AND_COMPLETED_CONTROL_AUDIT_PENDING',
        actual_old_coverage='E250 already has learned rank8 CP pair and triple products; '
                            'E251 shares field preprocessing/target mask/main hidden and '
                            'training protocol but has no these products. Capacity also changes.',
        aim='Bind existing interaction fit/inner improvements, numerical head convergence '
            'and actual fixed-surface history before proposing a different learner.',
        model_training_authorized=False,
        repeated_CP_rank_seed_parameter_scan=False), dict(
        task='robust_interaction_gp_audit', directory='line_mechanism/robust_interaction_gp',
        status='OBSERVATION_OBJECTIVE_AND_COMPLETED_COVERAGE_AUDIT_PENDING',
        aim='Audit historical order3 typed Gaussian interaction kernels and actual completed '
            'robust/quantile/Student-t/Laplace kernel supervision. Only if substantively '
            'uncovered and causally supported, propose matched Gaussian versus physical '
            'LAD latent-function training; engineering source/tests may be prepared.',
        map_mode_is_not_Bayesian_posterior_median=True,
        effect_unknown=True,
        root_read_source_required_before_worker_or_freeze=True,
        new_worker_or_formal_training_authorized=False,
        official_scores_not_used=True)]
    p = read(ROOT/'RESEARCH_PLAN.json')
    p['latest_causal_followup'] = dict(
        status='INTERACTION_GRAPH_AND_OBSERVATION_OBJECTIVE_AUDITS_PENDING',
        audits=audits, formal_training_started=False, new_candidate=False,
        completed_diagnostic_review='reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json',
        dense_recipe_retired=True, unsupported_pure_additive_followup_stopped=True,
        no_equivalence_from_name_absence=True,
        root_query_labels_not_used_for_diagnostic=True)
    p['current_structural_depth'] = (
        '88 formal jobs completed and reviewed; no new candidate or active formal worker. '
        'Root reviewed the fixed-basis additive LAD diagnostic and stopped unsupported '
        'pure-additive followup. Two bounded history/causal audits now examine actual '
        'interaction learning and Gaussian-versus-LAD observation objectives; no new '
        'model is approved, frozen, queued or trained.')
    save(ROOT/'RESEARCH_PLAN.json', p)
    save(ROOT/'proposals/POST_ADDITIVE_CAUSAL_AUDITS.json', dict(
        time=datetime.now(timezone.utc).isoformat(), proposer='current Codex',
        prior_cause='reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json',
        audits=audits, status='AUDITS_ONLY_NOT_APPROVED_MODEL_PROPOSALS',
        formal_jobs_started=0, new_candidate=False))
    path = ROOT/'SUPERVISOR.txt'
    lines = path.read_text('utf-8').splitlines()
    lines.insert(1, datetime.now().strftime('%Y-%m-%d %H:%M') +
        '最新审计支线：88正式job仍全审阅/无候选/无formal在训。'
        'interaction_learning_audit在line_mechanism/interaction_depth查旧E250学CP pair/triple'
        '(已实训不可重名)、单joint epoch/容量共变/真实head风险；'
        'robust_interaction_gp_audit在line_mechanism/robust_interaction_gp查旧order3 typed GP'
        'Gaussian likelihood/条件均值与物理L1监督，以及已完成robust/Student-t/quantile/Laplace'
        'kernel覆盖，未覆盖且有据才提出同origin控制和必要工程source/tests。'
        'MAP不得称Bayesian posterior median，固定尺度/长度/rank/seed扫描不算新机制。'
        '这两条仍审计提案，不是新worker/正式freeze或训练，root亲读后再授权boundedworker。'
        '两代理正在工作不重复唤醒。未root审阅的两个目录不进publication白名单。')
    path.write_text('\n'.join(lines)+'\n', 'utf-8')
    print(dict(status='TWO_BOUNDED_CAUSAL_AUDITS_PENDING', formal_jobs_started=0))


if __name__ == '__main__':
    main()
