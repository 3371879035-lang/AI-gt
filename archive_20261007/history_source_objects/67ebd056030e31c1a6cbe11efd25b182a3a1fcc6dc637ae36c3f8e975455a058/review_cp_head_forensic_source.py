"""Record root source review; does not import numerical libraries or run a fit."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parent
HERE = ROOT / 'line_mechanism/interaction_depth/head_forensic'

def read(path):
    return json.loads(path.read_text('utf-8'))

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')

def main():
    plan = read(HERE / 'SOURCE_PLAN.json')
    actual = {}
    for name, expected in plan['tool_source_files'].items():
        data = (HERE / name).read_bytes()
        actual[name] = hashlib.sha256(data).hexdigest()
        if actual[name] != expected:
            raise AssertionError('Source changed: ' + name)
        ast.parse(data.decode('utf-8'), filename=name)
    aggregate = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    if aggregate != plan['tool_source_hash']:
        raise AssertionError('Tool aggregate differs')
    engineering = read(HERE / 'ENGINEERING_STATUS.json')
    if engineering['status'] != 'DEFERRED_RESOURCE' or engineering['numerical_contracts_executed']:
        raise AssertionError('Re-read actual engineering state before changing authorization')
    report = dict(
        time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_SOURCE_REVIEWED_SYNTHETIC_CONTRACTS_PENDING_RESOURCE',
        source_hash=aggregate, source_files=actual, syntax_files_verified=len(actual),
        source_read_by='current Codex root',
        source_scope=[
            'Exact stored E250 refit checkpoint and original refit row order, not an invented selection checkpoint.',
            'Private copied-source loader, exact model/data/protocol hashes and original whole-refit metrics before any optimization.',
            'Fixed original main-field and CP pair/triple functions; no rank/order/basis/regularization variation.',
            'Float64 physical LAD head with primal/dual/constraint/backmapping checks and original float32 graph serving error.',
            'Restores old head in memory; no fitted checkpoint or rowwise output is saved.',
            'Only original refit labels are decoded. Historical internal rows belong to this refit fit boundary; no query evaluation.'
        ],
        numerical_tests_passed=False,
        numerical_contracts_authorized_when_resources_permit=True,
        resource_gate='One pre-import check: available >=5.9 GiB and >=2 logical cores estimated spare; otherwise return without waiting.',
        observed_engineering=engineering,
        actual_model_loaded=False, real_data_diagnostic_executed=False,
        real_data_diagnostic_authorized=False,
        prerequisite_for_real_fit='Root reads completed numerical contracts and current resource state before a separate bounded actual refit diagnostic.',
        certificate_limits=[
            'Optimization certificate in this fixed real-coefficient feature space only, not generalization or a noise floor.',
            'Numerical rank threshold does not tune capacity; extreme coefficients and float32 serving errors must remain explicit.',
            'Old frozen dependencies are exact; current library execution is not automatically historical bitwise reproduction.'
        ],
        formal_training_started=False, new_candidate=False,
        previous_completed_jobs=88, previous_reviewed_jobs=88)
    save(ROOT / 'reviews/CP_HEAD_FORENSIC_SOURCE_ROOT_REVIEW.json', report)
    research = read(ROOT / 'RESEARCH_PLAN.json')
    research['current_structural_depth'] = (
        '88 formal jobs completed/reviewed, no new candidate. Interaction-graph and robust-observation audits complete and reviewed. '
        'Exact same-refit E250 CP-head forensic source personally reviewed and hashes verified; six AST contracts pass, '
        'numerical contracts deferred because RAM was below 5.9 GiB. Source-only diagnostic is not formal training; no real fit authorized yet.')
    research['latest_causal_followup'] = dict(
        status=report['status'], directory='line_mechanism/interaction_depth/head_forensic',
        source_hash=aggregate, root_source_review='reviews/CP_HEAD_FORENSIC_SOURCE_ROOT_REVIEW.json',
        numerical_contracts_authorized_when_resources_permit=True, numerical_tests_passed=False,
        real_data_diagnostic_authorized=False, real_data_diagnostic_executed=False,
        formal_training_started=False, new_candidate=False)
    save(ROOT / 'RESEARCH_PLAN.json', research)
    current_path = ROOT / 'CURRENT_STATE.json'
    if current_path.exists():
        current = read(current_path)
        current['time'] = report['time']
        current['current_structural_depth'] = research['current_structural_depth']
        current['current_depth'] = research['current_structural_depth']
        current['latest_causal_followup'] = research['latest_causal_followup']
        save(current_path, current)
    supervisor = ROOT / 'SUPERVISOR.txt'
    lines = supervisor.read_text('utf-8').splitlines()
    current_beijing = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    latest = (
        current_beijing + '最新覆盖：88正式job全部审阅，无新增候选/在训/queue。interaction与robust历史审计已root亲读核验；'
        'E269实际physical residual单位更正及dev1 selection ADMM未收敛overlay留证。head_forensic源已交付且root亲读全部主源/loader/'
        'resource gate/合成contracts并核6源hash/AST，aggregate67e3992789a99f795e5dc894c33a3e1c19f3be33cf9e836cba6b5a56abb0db98。'
        '现工程仅DEFERRED_RESOURCE，agent一次RAM5.7711GiB<5.9，未导入torch/scipy或执行数值tests/加载真实模型/读取真实标签。'
        '下一次资源充足可先run_contracts.py；tests实际通过并root复核后才另行批准real forensic。不能把AST或源码审阅称数值PASS/'
        '已测优化gap/候选。interaction_learning_audit已完成，勿重复唤醒同任务；root报告reviews/CP_HEAD_FORENSIC_SOURCE_ROOT_REVIEW.json。')
    supervisor.write_text('\n'.join(lines[:1] + [latest] + lines[1:]) + '\n', 'utf-8')
    print(json.dumps(dict(status=report['status'], source_hash=aggregate, numerical_tests_passed=False,
        real_data_diagnostic_authorized=False), ensure_ascii=False))

if __name__ == '__main__':
    main()
