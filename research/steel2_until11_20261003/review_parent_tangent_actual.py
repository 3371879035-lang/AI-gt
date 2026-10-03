"""Root-read actual-engineering evidence; no label/model deserialization or fit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'line_parent_audit/tangent_audit/implementation'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    s = read(BASE / 'ACTUAL_SUMMARY.json')
    independent = read(BASE / 'review/ACTUAL_ENGINEERING_REVIEW.json')
    assert not independent['blockers']
    for name, value in s['source_and_report_sha256'].items():
        assert digest(BASE / name) == value, name
    for name, value in independent['hashes'].items():
        assert digest(BASE / name) == value, name
    assert digest(BASE / 'worker_template.py') == digest(ROOT / 'worker_template.py')
    cold = []
    for c in independent['cold_checks']:
        assert digest(BASE / c['report']) == c['report_sha256']
        report = read(BASE / c['report'])
        assert digest(Path(report['model_path'])) == c['model_sha256']
        assert c['numerical_pass'] and c['same_process_bitwise'] and c['fresh_process_bitwise']
        cold.append(c)
    for a in s['arms']:
        assert a['stage'] == 0 and a['certificate_pass']
        assert a['internal_fitted_MAE'] > a['internal_zero_MAE']
        assert digest(BASE / 'actual_smoke' / a['arm'] / 'curves.json') == a['curves_sha256']
    assert not s['outer_labels_decoded'] and not s['outer_score_computed']
    now = datetime.now(timezone.utc).isoformat()
    result = dict(
        time=now,
        status='ROOT_REVIEWED_CERTIFIED_INFIT_TANGENT_INTERNAL_NEGATIVE_STOP',
        formal_jobs_completed_and_reviewed=98,
        root_personally_read=[
            'parent_tangent.py','lad_map.py','stage_binding.py','actual_smoke.py',
            'ACTUAL_SUMMARY.json','ACTUAL_REVIEW.md','ACTUAL_BENCHMARK_INITIAL.json',
            'ACTUAL_BENCHMARK.json','WORKER_SMOKE.json',
            'actual_smoke/body/curves.json','actual_smoke/head/curves.json',
            'three actual cold-load reports','review/ACTUAL_ENGINEERING_REVIEW.json',
            '../honest_information/teacher_world/world_decoder.py',
            '../honest_information/teacher_world/prepare.py'],
        source_and_report_hashes=s['source_and_report_sha256'],
        independent_review_sha256=digest(BASE/'review/ACTUAL_ENGINEERING_REVIEW.json'),
        independent_review_blockers=0,
        anchor=s['benchmark_anchor'],
        actual_parameter_totals=s['parameter_totals'],
        arms=s['arms'],
        additional_nonzero_fit_only=s['additional_converged_fit_only'],
        cold_checks=cold,
        target_boundary=dict(authorized_target_rows=1376, selection_fit_rows=1100,
            internal_selection_rows=276, outer_targets_materialized=False,
            outer_score_computed=False,
            reader='Selective Fortran/C target storage reader. Only authorized tr values enter the full y argument; outer slots remain NaN. ZIP may decompress skipped bytes.'),
        factual_findings=[
            'Actual full19 BODY and original median-head derivative features each fit1100 rows and genuinely lose the zero-versus-one internal comparison. Both select0;1376-row refit intentionally serves the rebuilt anchor without derivative optimization.',
            'Certified BODY fit-only MAE falls3.7013264503 to3.6680747156s, while internal MAE rises4.9899357689 to5.0168238501s. This mechanism learns in-fit corrections but lacks internal transfer in this recipe; it is neither unexecuted nor numerically inert.',
            'Original parent anchor matches stored parent within2.84e-14 selection/5.68e-14 refit, not bitwise. Three actual same-process/fresh-process serialization checks are bitwise exact for their own saved models.',
            'The first reader safely rejected Fortran y storage; its failure and initial benchmark source hash are retained. Only engineering reader was repaired; main/solver/stage loader remain unchanged. Invalid reader execution is not scientific negative evidence.',
            'Penalized LAD objective includes L2 and must not be labeled unpenalized WMAPE; solver iterates are not candidate epochs. All actual certificates passed the original fixed tolerances.',
            'Current-fit parent already learned its current-fit labels. Derivative calibration is not OOF, and this one reused-fold internal experiment is not an outer score, independent replication, noise bound or official gain.',
            'Static complete teacher committees/shared semantic log-shifts already trained as B12. A possible child must change derivative supervision boundary with independently calibrated per-world coordinates, rather than rename those completed experiments.'
        ],
        decision='reject_recipe',
        recipe_scope='Complete-current-fit backbone/head32-JVP with in-fit fixed physical LAD+L2 .003, seed261003; no formal repeated dev0 or rank/penalty/seed scan',
        formal_freeze_authorized=False, new_candidate=False,
        next_source_only='Separate per-teacher-world tangent calibration on rows excluded from the corresponding teacher; body/head/zero controls. No real load, worker or freeze until root reads source/tests.',
        resource_summary=s['resources'],
        publication_boundary='Only reviewed source and compact aggregate evidence; WORKER_SMOKE, cold bindings, labels, inputs, predictions and models stay local.')
    (ROOT/'reviews/PARENT_TANGENT_ACTUAL_ROOT_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth']='98 completed formal jobs root reviewed. Actual full19 BODY/head tangent dev0 internal corrections both lose; certified active fit and three real cold-load checks passed, but this in-fit recipe is retired without formal rerun. Separate teacher-excluded derivative-calibration child remains SOURCE-only.'
    plan['parent_tangent_boundary']='Finite32-direction physical complete19 JVP in-fit actual engineering completed. Parent anchor numerically reproduces W07; body/head corrector internal MAEs worsen and both select0. Not OOF, not an outer score or candidate. Baseline dependencies remain hash-bound external files.'
    plan['parent_tangent_actual_feedback']=result['factual_findings']
    plan['latest_causal_followup']=dict(
        status='INFIT_TANGENT_STOP_HONEST_WORLD_CHILD_SOURCE_ONLY_PENDING',
        completed_directory='line_parent_audit/tangent_audit/implementation',
        root_actual_review='reviews/PARENT_TANGENT_ACTUAL_ROOT_REVIEW.json',
        actual_benchmark='complete', actual_worker='complete_internal_negative',
        actual_cold_load='three_actual_same_and_fresh_process_pass',
        child_directory='line_parent_audit/tangent_audit/honest_world',
        child_real_model_data_load_authorized=False,
        child_formal_freeze_authorized=False, formal_training_started=False,
        new_candidate=False,
        hypothesis='Calibrate each teacher physical derivative only on its own excluded block, retain separate per-world coordinates, average corrected Time worlds; same original fixed solver and exact controls.',
        ancestry_caution='B12 complete19 teacher committees/shared semantic gating and generic NTK already trained; teacher size/self-inclusion change together. This child is a supervision-boundary test in actual derivative geometry, not a new committee claim.')
    (ROOT/'RESEARCH_PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    led=read(ROOT/'REVIEW_LEDGER.json')
    key='parent_tangent_actual_internal_dev0_stop'
    if not any(x.get('review_id')==key for x in led):
        led.append(dict(review_id=key,time=now,family='full_parent_physical_parameter_tangent',
            recipe_hash=s['source_and_report_sha256']['parent_tangent.py'],
            decision='reject_recipe', valid_evidence=False,
            engineering_evidence_valid=True, policy_numeric_reward_eligible=False,
            evidence_scope='Internal-only actual learning_calls; no outer matched-parent reward. valid_evidence=False excludes this engineering record from formal-fold numeric policy summary.',
            source_review='reviews/PARENT_TANGENT_ACTUAL_ROOT_REVIEW.json',
            seconds=sum(a['seconds'] for a in s['arms']),
            formal_jobs_added=0, next_child_status='source_only'))
        (ROOT/'REVIEW_LEDGER.json').write_text(json.dumps(led,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sup=ROOT/'SUPERVISOR.txt'
    text=sup.read_text(encoding='utf-8').splitlines()
    latest=f'{now}最新覆盖：98 formal全审阅，无新候选/queue/在训。full19 BODY/head tangent实际dev0内部比较分别4.98994→5.01682/5.06313s，两臂选0；BODY fit-only真实3.70133→3.66807s，证书与三次实际独立coldload PASS不代表泛化，当前in-fit配方STOP，不再formal重跑dev0或扫rank/lambda/seed。Fortran reader修复、首次失败/benchmark保留，outer值NaN未读未评分；root亲读全部实际source/curve/cert并独立review0阻断，reviews/PARENT_TANGENT_ACTUAL_ROOT_REVIEW.json留证。parent_tangent_coverage正在honest_world仅source+synthetic：每world严格teacher_hold校准自己的完整physical-JVP、独立beta坐标/zero-head-body控制；B12旧共享semantic committee已实训不可重名。旧world metadata继承fullparent fit_hash须以原teacher fit_trace证明并构建新validated binding，不改旧字节；source/tests root审阅后才授权真实worker。该代理工作中不重复唤醒，其他完成代理不重叫；所有旧边界继续有效。'
    text.insert(1,latest)
    sup.write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],reviewed_formal=98,new_candidate=False,child='SOURCE_ONLY'),ensure_ascii=False))

if __name__=='__main__':
    main()
