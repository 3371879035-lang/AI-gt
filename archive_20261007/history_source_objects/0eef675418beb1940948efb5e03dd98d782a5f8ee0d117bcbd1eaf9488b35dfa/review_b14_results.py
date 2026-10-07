"""Record root's actual six-job result and curve review, not a new experiment."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
from controller import read, save
from record_completed_reviews import record

ROOT = Path(__file__).resolve().parent
SOURCE = '8f02da9699b2ff50542fa46d809624905c2e63776f4029ccebc09d92c6709125'
ARMS = ['CPJ0_NativeWarmControl', 'CPJ1_BoundedHeadControl', 'CPJ2_ProfiledBasisBody']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    evidence, pairs, lookup = [], [], {}
    for arm in ARMS:
        for fold in ('dev0', 'dev1'):
            p = ROOT / 'results' / f'{arm}_{fold}.json'
            result = read(p)
            assert result['status'] == 'completed' and result['source_hash'] == SOURCE
            assert not result['outer_labels_used_for_selection']
            assert not result['official_scores_used_for_fit_calibration_or_reward']
            cp = Path(result['curves_path'])
            curves = read(cp)
            budget = result['selected_settings']['epochs']
            assert len(curves['selection_diagnostics']['warm']) == 40
            assert len(curves['refit_diagnostics']['warm']) == 40
            summaries = {}
            for stage in ('selection', 'refit'):
                rows = curves[stage]
                certs = [x['certificate'] for x in rows if 'certificate' in x]
                assert all(c['success'] for c in certs)
                accepted = [x for x in rows if x.get('accepted')]
                assert all(x['raw_profile_after'] < x['raw_profile_before'] for x in accepted)
                diag = curves[stage + '_diagnostics']
                assert diag['actual_profile_steps_accepted'] == len(accepted)
                summaries[stage] = dict(
                    native=rows[0], selected=[x for x in rows if x['epoch'] == budget],
                    last=rows[-1], warm_head_L1_budget=diag['warm_head_L1_budget'],
                    attempted=diag['actual_profile_steps_attempted'],
                    accepted=diag['actual_profile_steps_accepted'],
                    fit_only_stagnation_stop=diag['fit_only_stagnation_stop'],
                    max_certificate_error=max((max(c['checks'].values()) for c in certs), default=0.0))
            evidence.append(dict(job_id=result['job_id'], source_hash=SOURCE,
                result_sha256=sha(p), curves_sha256=sha(cp), model_sha256=result['model_sha256'],
                prediction_sha256=result['prediction_sha256'], outer=result['metrics'],
                matched_parent=result['parent_metrics'], fit=result['train_metrics'],
                inner=result['selection_metrics'], selected_budget=budget,
                delta_vs_same_fold_W07=result['score_delta_vs_same_local_parent'],
                seconds=result['seconds'], curve_evidence=summaries))
            lookup[arm, fold] = result
    for fold in ('dev0', 'dev1'):
        native, head, body = [lookup[a, fold] for a in ARMS]
        pairs.append(dict(fold=fold,
            head_minus_native_score=head['metrics']['score']-native['metrics']['score'],
            body_minus_head_score=body['metrics']['score']-head['metrics']['score'],
            body_minus_native_score=body['metrics']['score']-native['metrics']['score']))
    diagnosis = (
        'Same CP architecture, fixed40-epoch lawful random warm, raw-coordinate warm-head L1 budget, '
        'exact physical LAD head solves and dual-envelope body proposals all actually executed. '
        'Both body selections accept all8 fit-descent steps; full selection-fit Time MAE falls '
        '3.94256 to3.63220 and4.24943 to3.90438. Internally selected budgets4/6 fresh-refit '
        'successfully, lowering refit Time MAE4.06700 to3.89331 and4.12267 to3.94070. '
        'Nevertheless body versus bounded-head outer score changes are-0.0002231128/-0.0008952929, '
        'and versus matched W07 -0.2642572301/-0.3734366137. Head alone selects native fallback '
        'on dev0 and loses0.0020647615 to native on dev1. Actual convex certificates pass and '
        'body learning is active; fitting and internal selection gains do not establish transfer. '
        'Reject this fit-risk profiled-body recipe without more radius/step/seed/lr/rank sweeps. '
        'The raw-head L1 budget includes unused masked coordinates and does not bound body complexity. '
        'Three arms have different candidate opportunities and compute. All dev folds are reused; '
        'no noise-bound, official improvement, or candidate claim. A fit-internal cross-transfer '
        'training objective is the next source-only hypothesis, not a new CP graph or honest OOF '
        'teacher: warm body has already seen all current-fit labels. Full-current-fit readout '
        'deployment stays separate; actual opposite-half risk must govern accepted body moves.')
    save(ROOT / 'reviews/B14_PROFILED_CP_ROOT_RESULT_REVIEW.json', dict(
        time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_REVIEWED_ACTIVE_MECHANISM_NO_GENERALIZATION_GAIN',
        root_personally_read_all_six_results_and_selection_refit_curves=True,
        local_only=True, reused_development=True, new_candidate=False,
        official_scores_used_for_fit_selection_reward=False,
        source_hash=SOURCE, exact_control_comparisons=pairs,
        diagnosis=diagnosis, evidence=evidence))
    record('profiled_CP_physical_LAD_two_fold', 'physical_LAD_profiled_CP_body', ARMS,
           'reject_recipe', diagnosis, 'CPJ2_ProfiledBasisBody')
    plan = read(ROOT / 'RESEARCH_PLAN.json')
    plan['current_structural_depth'] = (
        '94 formal jobs completed and root reviewed. B14 exact bounded LAD and body profile '
        'actively descend fit risk but lose both matched W07 and head controls. No new candidate. '
        'A different fit-internal cross-transfer objective is being implemented and synthetically '
        'tested; no new worker/freeze/real training yet.')
    plan['B14_feedback'] = diagnosis
    plan['latest_causal_followup'] = dict(
        status='CROSS_TRANSFER_SOURCE_AND_SYNTHETIC_CONTRACTS_PENDING_ROOT_REVIEW',
        directory='line_mechanism/interaction_depth/variable_projection_audit/cross_transfer',
        formal_training_started=False, new_candidate=False,
        completed_root_review='reviews/B14_PROFILED_CP_ROOT_RESULT_REVIEW.json',
        completed_source_hash=SOURCE,
        boundary='Only head fit excludes opposite half. Warm body sees full current-fit labels. '
                 'Not honest OOF, not an independent validation world.',
        proposed_gradient='Stopped head gradient is a proposal, not exact implicit/envelope cross-risk derivative.',
        root_actual_worker_and_coldload_gate_required_before_freeze=True)
    save(ROOT / 'RESEARCH_PLAN.json', plan)
    gatepath = ROOT / 'reviews/B14_PROFILED_CP_ROOT_ENGINEERING_REVIEW.json'
    gate = read(gatepath)
    gate['approval_status_is_historical_timepoint'] = True
    gate['subsequent_lifecycle'] = dict(formal_source_hash=SOURCE, completed_formal_jobs=6,
        result_review='reviews/B14_PROFILED_CP_ROOT_RESULT_REVIEW.json',
        scientific_outcome='REJECTED_NO_CANDIDATE')
    save(gatepath, gate)
    path = ROOT / 'SUPERVISOR.txt'
    lines = path.read_text('utf-8').splitlines()
    lines.insert(1, datetime.now().strftime('%Y-%m-%d %H:%M') +
        '最新B14完成覆盖：94正式job已root亲读所有results和selection/refit曲线并全审阅。'
        '同CP原graph/40warm/固定raw-head L1预算，exact physical LAD+dual-envelope body确实8/8步下降；'
        'selection-fit Time3.94→3.63/4.25→3.90，refit3.89/3.94，但body对head两fold分差'
        '-0.00022311/-0.00089529、对同fold W07 -0.26426/-0.37344，当前配方拒绝不扫step/radius/seed/lr。'
        '无新候选/队列/在训，controller健康。variable_projection_depth_audit在cross_transfer仅实现'
        'fit内部opposite-half读头的transfer-risk监督与synthetic contracts；warmbody已见全fit标签，'
        '不是honest OOF或新留出，stop-head梯度仅proposal须actual cross-risk重解验收。尚无root新源审批'
        '/worker/freeze/正式训练；完成后root亲读source/tests再bounded真实worker selection→refit冷加载才freeze。'
        '其他完成旧代理不重复唤醒。root报告reviews/B14_PROFILED_CP_ROOT_RESULT_REVIEW.json。')
    path.write_text('\n'.join(lines) + '\n', 'utf-8')
    print(dict(reviewed=len(read(ROOT/'reviewed_jobs.json')), controls=pairs, candidate=False))


if __name__ == '__main__':
    main()
