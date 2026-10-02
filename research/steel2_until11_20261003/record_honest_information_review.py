"""Root review of completed fit-only diagnosis, without publishing row arrays."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parent
SCOPE = ROOT / 'line_parent_audit/honest_information'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def main():
    diagnostic = read(SCOPE/'HONEST_INFORMATION_DIAGNOSTIC.json')
    bindings = (diagnostic['source_hashes'] + diagnostic['actual19_conditional_and_capacity_results']
                + diagnostic['executed_frozen_mixture_source_proof'])
    verified = 0
    for item in bindings:
        assert sha(item['path']) == item['sha256'], item['path']
        verified += 1
    assert sha(SCOPE/'diagnose_fit_information.py') == diagnostic['script_sha256']
    teacher_files = 0
    for check in diagnostic['teacher_checks']:
        for member in check['members']:
            assert sha(member['weight_path']) == member['weight_sha256']
            assert sha(Path(member['weight_path']).with_name('MODEL.json')) == member['metadata_sha256']
            teacher_files += 2
        cache = ROOT.parent/'20261001_until20/cache/canonical_data/canonical_fits'/check['canonical_identity'][:24]/'models'
        for name, expected in check['canonical_models_hashes'].items():
            assert sha(cache/name) == expected, str(cache/name)
            teacher_files += 1
    assert len(diagnostic['reports']) == 4 and len(diagnostic['teacher_checks']) == 16
    assert all(r['oof_reference_replay_max_abs'] < 1e-8 and not r['query_targets_accessed'] for r in diagnostic['reports'])
    assert all(r['status']=='completed' and not r['official_scores_used_for_fitting']
               and not r['outer_labels_used_for_selection']
               for r in diagnostic['actual19_conditional_and_capacity_results'])
    review = dict(
        time=datetime.now(timezone.utc).isoformat(), read_by='current Codex root',
        status='FIT_ONLY_DIAGNOSIS_REVIEWED_PAIRED_BOUNDARY_IMPLEMENTATION_PENDING',
        diagnostic_sha256=sha(SCOPE/'HONEST_INFORMATION_DIAGNOSTIC.json'),
        verified_source_result_bindings=verified, verified_teacher_files=teacher_files,
        formal_completed_reviewed_jobs=74, new_formal_training_started=False,
        current_fit_risks=[dict(fold=r['fold'],stage=r['stage'],in_fit=r['in_fit']['wmape'],
            row_excluding_oof=r['honest_oof']['wmape'],residual_correlation=r['residual_correlation'],
            prediction_mean_abs_difference=r['paired_prediction_mean_abs']) for r in diagnostic['reports']],
        causal_limit='Self-inclusion and teacher fitted sample size both differ; a distribution gap does not identify B10 failure cause.',
        stopped_generic_proposal='Complete19 OOF gating/attention/mixture and capacity matching were already trained historically; source/result binding proves coverage.',
        reviewed_frozen_lad_source='Old source learns constant functional contrast weights or nominal-spout weights via LAD, not the same input-conditioned original-branch log-shift graph.',
        allowed_followup='Audit exact old attention/PC graph for equivalence first. Only if distinct, implement the identical-parameter in-fit versus OOF semantic19 branch-log-shift causal control, retaining true baseline and full-fit serving.',
        followup_gates=['Historical non-equivalence','fit-only scaling and exact recipe/seed/row scope',
            'original-function zero initialization','engineering scope rejection tests',
            'real internal-selection to refit bounded smoke','independent process cold load',
            'root actual-source and curves review before freeze'],
        statistical_gain=False, new_candidate=False, official_receipt_used_for_fit=False,
        unpublished_row_arrays=True, reused_development_folds=True)
    save(ROOT/'reviews/HONEST_INFORMATION_ROOT_REVIEW.json',review)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['latest_causal_followup']=dict(status=review['status'],review='reviews/HONEST_INFORMATION_ROOT_REVIEW.json',
        mechanism=review['allowed_followup'],formal_training_started=False, engineering_pending=True)
    save(ROOT/'RESEARCH_PLAN.json',plan)
    supervisor=ROOT/'SUPERVISOR.txt'
    text=supervisor.read_text(encoding='utf-8')
    marker='2026-10-03 04:00最新诊断覆盖：'
    if marker not in text:
        lines=text.splitlines(keepends=True)
        lines.insert(1, marker+'74正式job仍全完成审阅，控制器健康空闲。完整19 current-fit in-fit/OOF诊断已完成，16真实teacher重放与原OOF差<1e-8；风险gap存在但样本量与self-inclusion混杂，不当因果证明。实际历史C078/079/080及C084/085/086已18完成，旧19 OOF gating不是新方向。root亲读诊断source和冻结LAD并验source/result/teacher哈希后，允许line_parent_audit/honest_information/paired_branch继续审计同参数input-conditioned原branch log-shift的in-fit vs OOF边界，仍实现/测试无新正式训练；旧Attention/PC若同图则停止，若不同必须完整tests和真实worker selection→refit独立cold-load，root读source/曲线后才freeze。不可扫seed/lr/penalty或把重命名当新机制。不要重复唤醒正在工作的full_parent_function_audit。\n')
        supervisor.write_text(''.join(lines),encoding='utf-8')
    print(json.dumps({k:review[k] for k in ('status','verified_source_result_bindings','verified_teacher_files','formal_completed_reviewed_jobs')},ensure_ascii=False))

if __name__=='__main__':
    main()
