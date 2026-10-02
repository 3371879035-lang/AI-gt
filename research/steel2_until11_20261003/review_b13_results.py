"""Record Codex's review after personally reading the four full-budget curves."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
from controller import read, save
from record_completed_reviews import record

ROOT = Path(__file__).resolve().parent
SOURCE = '22f8d3ed5fc71e593650b88753d1c2e7d22e33018a7092e0dffc3e371894ff67'
ARMS = ['DATA_A0_NeutralComplete', 'DATA_A1_DataAwareComplete']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    report_rows = []
    lookup = {}
    for arm in ARMS:
        for fold in ('dev0', 'dev1'):
            job_id = arm + '_' + fold
            result_path = ROOT / 'results' / (job_id + '.json')
            result = read(result_path)
            assert result['source_hash'] == SOURCE
            curves_path = Path(result['curves_path'])
            curves = read(curves_path)
            targets = {}
            for ti, target in enumerate(('Iron', 'Time')):
                rows = [x for x in curves['selection'] if x['target'] == target]
                assert rows[0]['epoch'] == 0 and rows[-1]['epoch'] == 256
                assert len(rows) == 257
                chosen = result['selected_settings']['target_epochs'][ti]
                picks = (0, 1, chosen, 64, 128, 192, 256)
                refit_rows = [x for x in curves['refit'] if x['target'] == target]
                assert refit_rows[-1]['epoch'] == chosen
                targets[target] = dict(
                    selected_epoch=chosen,
                    selection_representatives=[x for x in rows if x['epoch'] in picks],
                    refit_end=refit_rows[-1])
            item = dict(job_id=job_id, source_hash=SOURCE,
                        result_sha256=sha(result_path), curves_sha256=sha(curves_path),
                        outer=result['metrics'], fit=result['train_metrics'],
                        inner=result['selection_metrics'], seconds=result['seconds'],
                        delta_vs_same_fold_W07=result['score_delta_vs_same_local_parent'],
                        target_curves=targets)
            lookup[(arm, fold)] = result
            report_rows.append(item)
    paired = []
    for fold in ('dev0', 'dev1'):
        neutral, aware = [lookup[(a, fold)] for a in ARMS]
        paired.append(dict(
            fold=fold,
            dataaware_minus_neutral_local_score=aware['metrics']['score']-neutral['metrics']['score'],
            dataaware_minus_neutral_Iron_WMAPE=aware['metrics']['wmape_iron']-neutral['metrics']['wmape_iron'],
            dataaware_minus_neutral_Time_WMAPE=aware['metrics']['wmape_time']-neutral['metrics']['wmape_time']))
    diagnosis = (
        'Both independent complete256-epoch target-native graphs really trained. '
        'Fit-only unitvariance initialization, trainable field maps/input scales/parametric Mish, '
        'scheduled regularizers and independent target checkpoints are active, not inert. '
        'Dataaware initialization versus exact neutral control improves dev0 by0.1099108943 '
        'local points but harms dev1 by0.1865329526; outer Iron is worse on both. '
        'All four full predictors are0.4860-0.6726 local points below matched W07. '
        'Later selection-fit WMAPE approaches0.001 for both targets while internal Time MAE '
        'ends5.8763-6.3317s and Iron22.8051-26.2289kg; target-specific earlier selection '
        'does not make these full predictors competitive. Dense function learning fits the '
        'training data but does not transfer reliably. Retire this compound dense recipe '
        'without seed/lr/width/dropout/clock sweeps. The elapsed39.6-46.7s full workers '
        'do not support a claim that the256-epoch budget was never executed or that GPU alone '
        'fixes generalization. No proof of irreducible noise or failure of every independent '
        'neural model. Audit actual old learned-additive results before any restricted graph; '
        'E251 already implements learned field functions, so additive naming is not novelty. '
        'No new candidate or official improvement claim; both dev folds were reused.')
    report = dict(time=datetime.now(timezone.utc).isoformat(),
                  status='ROOT_REVIEWED_FULL_BUDGET_COMPOUND_RECIPE_REJECTED',
                  root_personally_read_all_four_results_and_representative_curves=True,
                  full_budget_epochs_per_target=256,
                  local_only=True, development_reused=True,
                  official_scores_used_in_fit_selection_reward=False,
                  exact_control_comparisons=paired, evidence=report_rows,
                  diagnosis=diagnosis, candidate=False,
                  next_step='Historical learned-additive equivalence and fit/inner gap audit; '
                            'restricted-function/variable-projection proposal pending, not frozen/trained.')
    save(ROOT / 'reviews/B13_DATAAWARE_ROOT_RESULT_REVIEW.json', report)
    record('independent_dataaware_complete_two_fold',
           'independent_dataaware_parametric_physical_median_mlp', ARMS,
           'reject_recipe', diagnosis, 'DATA_A1_DataAwareComplete')
    plan = read(ROOT / 'RESEARCH_PLAN.json')
    plan['current_structural_depth'] = (
        '88 formal jobs completed and personally source/result/curve reviewed. '
        'B13 full256-epoch independent target graphs lose both matching W07 folds; '
        'dataaware versus neutral control is mixed, dense recipe retired. '
        'No new candidate. Learned-additive history and a genuinely different '
        'function restriction/supervision are under audit, not formal training.')
    plan['B13_feedback'] = diagnosis
    plan['latest_causal_followup'] = dict(
        status='LEARNED_ADDITIVE_HISTORY_AND_CAUSAL_RESTRICTION_AUDIT_PENDING',
        formal_training_started=False,
        previous_completed_source_hash=SOURCE,
        completed_root_review='reviews/B13_DATAAWARE_ROOT_RESULT_REVIEW.json',
        audit_directory='line_mechanism/independent_additive',
        old_learned_additive_E251_covered=True,
        no_raw_skip_only_or_fixed_spline_rename=True,
        prior_failed_recipes_retired=True, new_candidate=False,
        gpu_handoff='gpu_handoff/GPU_HANDOFF.md', gpu_execution=False)
    save(ROOT / 'RESEARCH_PLAN.json', plan)
    # Preserve the approval-time source gate; append the actual subsequent outcome.
    gate_path = ROOT / 'reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json'
    gate = read(gate_path)
    gate['approval_status_is_historical_timepoint'] = True
    gate['subsequent_lifecycle'] = dict(formal_source_hash=SOURCE,
        completed_formal_jobs=4, full_budget_result_reviewed=True,
        result_review='reviews/B13_DATAAWARE_ROOT_RESULT_REVIEW.json',
        scientific_outcome='REJECTED_NO_CANDIDATE')
    save(gate_path, gate)
    supervisor_path = ROOT / 'SUPERVISOR.txt'
    lines = supervisor_path.read_text('utf-8').splitlines()
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M')
    lines.insert(1, stamp + '最新B13完成覆盖：88正式job已全部亲读结果与代表selection/refit曲线审阅。'
        '完整256epoch每target实际执行，neutral/dataaware四job各39.6-46.7秒，'
        '相对匹配W07均负(-0.4860至-0.6726本地分)；dataaware对neutral一fold正一fold负，'
        'Iron两fold变坏。后期fit风险约0.001、内部Time风险仍约5.88-6.33s，'
        '不是未执行或工程惰性，dense配方拒绝不扫seed/lr/width/dropout/clock。'
        '无新候选，不能证明噪声下界或所有独立模型失败。'
        'mechanism_depth_models在line_mechanism/independent_additive审计实际旧E251逐字段可学加法函数'
        '及fit/inner差；旧additive已覆盖，不以raw跳线或固定spline改名重做。'
        '只有真正不同的受限函数/凸LAD可变投影监督机制有证据才实现测试、root读后冻结，'
        '目前没有新正式训练。不要重复唤醒工作中代理。'
        'B13source22f8d3ed5fc71e593650b88753d1c2e7d22e33018a7092e0dffc3e371894ff67；'
        'root因果报告reviews/B13_DATAAWARE_ROOT_RESULT_REVIEW.json。'
        'GPU_HANDOFF仍是84job时点的聚合审计，不是GPU执行；88实际状态以CURRENT_STATE/snapshot为准。')
    supervisor_path.write_text('\n'.join(lines)+'\n', 'utf-8')
    print(dict(reviewed=len(read(ROOT/'reviewed_jobs.json')),
               formal_source_hash=SOURCE, controls=paired, candidate=False))


if __name__ == '__main__':
    main()
