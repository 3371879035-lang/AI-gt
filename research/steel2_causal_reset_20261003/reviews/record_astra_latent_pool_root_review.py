"""Record completed independent audit and bounded next step; authorizes no fit."""
import datetime
import hashlib
import json
import pathlib

R = pathlib.Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def main():
    astra_path = R / 'reviews/ASTRA_ULTRA_LATENT_POOL_AUDIT.json'
    parent_path = R / 'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json'
    peer_path = R / 'reviews/LATENT_POOL_INDEPENDENT_SOURCE_REVIEW.json'
    astra, parent, peer = [read(p) for p in (astra_path, parent_path, peer_path)]
    assert sha(astra_path) == '23f524592de18aa8ee72ce0ca24c60c158ddd51c4730739256f740d0a94f1be5'
    assert astra['decision']['scientific_launch_blockers_found'] == 0
    assert parent['status'] == 'ROOT_METADATA_BOUNDARY_VERIFIED' and not parent['failed']
    assert peer['source_boundary_blocking_count'] == 0
    original = R / 'model_dream/research_policy_reset_after_complete_failures'
    expected = {
        'source.py': '89733d92cf2ebcac9ff478f0209376c7e464e21d66e296aa32c63ecd45dfafc4',
        'protocol.json': '481f97ec245f8f6ceb829ced2c4fcdd72508521e232614b7021bc8810f4eda85',
        'adapter/main.py': '527e4d70bf5b7f051bf05654e6bf5f79a213f911043fa6a1d4cdcee0616c7500',
        'adapter/run.py': '92b6f2695c41c7de186381b4c8097b40f0a0616ef4faaf1fd62a9c2c1a725c9d',
    }
    for rel, digest in expected.items():
        assert sha(original / rel) == digest, rel
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {
        'status': 'ROOT_READ_ASTRA_COMPLETE_SCIENTIFIC_PILOT_ELIGIBLE_ENGINEERING_HOLD',
        'time_utc': now, 'model': 'gpt-6-astra', 'reasoning_effort': 'ultra',
        'direct_user_authorization': '你可以拍个子代理来检查，然后用Astraulra思考',
        'audit_bindings': {str(p.relative_to(R)): sha(p) for p in (astra_path, parent_path, peer_path)},
        'original_proposal_source_bindings': expected,
        'root_personally_read': ['complete graph/main/helper/protocol/decision/generated engineering tests', 'complete Astra and peer reports', 'baseline_protocol member/current-fit-calibration/crossfit/nested_bundle implementation', 'canonical_parent training/query/identity/serialization implementation'],
        'root_parent_checks': parent['check_count'],
        'root_parent_failed_checks': len(parent['failed']),
        'confirmed_limits': [
            'Affine support label embedding leaves only attention-weighted Time mean after pooling. Width48 is not48 label statistics or a richer conditional-label-distribution proof.',
            'Old joint-PC already has active postpool nonlinear query updates. Current novelty is narrowly latent support pooling before the common decoder.',
            'Reused dev and historically chosen parent recipes preclude untouched holdout and whole-pipeline LOO claims.',
            'Legal OOF parent origins have different training sizes from internal serving parent; the resulting residual-target distribution shift remains an unresolved hypothesis.',
        ],
        'required_execution_repairs': [
            'Stage return persistence before refit, phase/failure receipts, no redoing completed fits.',
            'Periodically measured whole-machine CPU/native1 and RAM guards; owned-only process identity and child receipts; safe independent-arm parallel admission.',
            'Explicit heavy-import order, new helper-specific mock fault/resource/identity contracts and separate root gate.',
        ],
        'model_feedback_sent': 'Ask original proposer to state the limitation repaired, a selected-checkpoint falsifier, and a public proceed/STOP decision. No static recipe substitution.',
        'next_source_directory': 'model_dream/latent_pool_runtime_fix_v1',
        'next_source_state': 'MECHANICAL_SOURCE_REPAIR_IN_PROGRESS_NO_ACTUAL_GATE',
        'new_official_fits': 0, 'official_gain_established': False,
        'actual_execution_authorized_by_this_report': False,
        'finite_scientific_scope': 'At most the original single dev0 pair, scientific recipe unchanged, only after new helper gate. Internal evidence only; no outer scoring or submission automatic upload.',
    }
    write(R / 'reviews/LATENT_POOL_ASTRA_ROOT_REVIEW.json', report)
    update = {
        'review': 'reviews/LATENT_POOL_ASTRA_ROOT_REVIEW.json',
        'status': report['status'], 'model': report['model'], 'reasoning_effort': 'ultra',
        'source_repair': report['next_source_directory'], 'actual_fits_started': False,
        'scientific_gain': False, 'time_utc': now,
    }
    state = read(R / 'CURRENT_STATE.json')
    state['independent_astra_ultra_audit'] = update
    state['latest_update_utc'] = now
    state.setdefault('current_autonomous_research', {})['research_policy_reset_after_complete_failures'] = 'SOURCE reviewed by root/peer/Astra. Limited graph distinction; affine-label mean bottleneck disclosed. New mechanical frozen helper pending contracts/root gate. No actual fits.'
    write(R / 'CURRENT_STATE.json', state)
    plan = read(R / 'RESEARCH_PLAN.json')
    plan['independent_astra_ultra_audit'] = update
    plan['latest_update_utc'] = now
    plan.setdefault('current_autonomous_research', {})['research_policy_reset_after_complete_failures'] = state['current_autonomous_research']['research_policy_reset_after_complete_failures']
    write(R / 'RESEARCH_PLAN.json', plan)
    with (R / 'SUPERVISOR.txt').open('a', encoding='utf-8') as f:
        f.write('\n最新独立审计 ' + now + '：用户明确授权 Astra ultra。本次 astra_ultra_latent_pool_audit 完成，root已亲读完整报告及对应实际源；科学固定pair可有限pilot，但新helper机械HOLD。label线性导致仅weightedmean统计，旧jointPC已有postpool非线性，不能夸大表达能力或首次家族。root另验4678父metadata/身份/source/索引合同0失败，不解码目标/不加载模型。OOF和internal父训练集大小差带来的残差目标错位仍未隔离。原提案者正在 model_dream/latent_pool_runtime_fix_v1 独立修阶段即时持久化/失败回执/周期CPU和RAM/精确子进程身份/安全两臂并行，科学main/source预算不改；原目录字节不改。未新ROOT_GATE/officialfit。读 MODEL RESEARCH_RESPONSE、mechanical contracts 和独立审阅后root亲读gate再一次fixedpair，不把修复源ready当训练；完整结果才反馈模型，不能静态菜单替换或重复旧fits。审计reviews/LATENT_POOL_ASTRA_ROOT_REVIEW优先，旧sourceinprogress文字已过时。\n')
    with (R / 'HISTORY_DEFECTS_AND_RESEARCH_RESET.txt').open('a', encoding='utf-8') as f:
        f.write('\n新增独立Astra ultra审计 ' + now + '：检索架构名称/latent维数不能替代信息路径分析。新latent聚合的线性标签编码仅保留加权均值，不能称丰富标签分布；旧jointPC早已有活跃postpool非线性。合法OOF训练origin与完整current-fit queryorigin的父训练样本量不同，修正目标的统计迁移是具体未决问题，不是已证根因。下一pilot需要被选checkpoint的memory/transfer/order作用、共同进度fit/inner轨迹和可证伪解释；末态梯度或胜弱对照不足。执行器必须阶段完成即保存，refit中断不能再丢selection证据。工程修复正在独立快照，无新实际fit。当前已有IC01诊断候选ZIP，官方成绩仍未知；旧“无ZIP”文字仅历史时点。\n')
    print(json.dumps(update, ensure_ascii=False))

if __name__ == '__main__':
    main()
