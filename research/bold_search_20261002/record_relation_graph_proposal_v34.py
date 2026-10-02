"""Save measured negative feedback and a new finite graph-structure hypothesis."""
from datetime import datetime
from common import ROOT, read, write, sha, alive

p = ROOT / 'arithmetic_origin_v33'
assert read(p / 'REPORT.json')['status'] == 'finite_wave_completed'
assert read(p / 'PRE_METRIC_GATE.json')['passed']
assert not alive(read(p / 'DRIVER.json')['identity'])
audit = read(p / 'AUDIT_DRIVER.json')
assert alive(audit['identity']) or (p / 'AUDIT_COMPLETED.json').exists()
proposal = dict(status='proposal_only_full_model_not_implemented',created=datetime.now().astimezone().isoformat(),
    source_written=False,engineering_checks_complete=False,independent_freeze_complete=False,training_started=False,
    primary_sources=['https://github.com/jyansir/t2g-former',
        'https://arxiv.org/html/2211.16887v2',
        'https://raw.githubusercontent.com/jyansir/t2g-former/master/bin/t2g_former.py'],
    inspected_primary_sections='Paper3.1/3.2 and4.2; author MultiheadGEAttention75-229 and cross-level readout344-375.',
    actual_negative_evidence=[dict(phase='column_origin_v32',root_review_sha256=sha(ROOT/'column_origin_v32/ROOT_CURVE_INTERPRETATION.json'),
        winner=read(ROOT/'column_origin_v32/OUTER_REVIEW.json')['aggregates']),
        dict(phase='arithmetic_origin_v33',status='all_refits_and_control_gate_complete_independent_audit_running',
        report_sha256=sha(p/'REPORT.json'),winner=read(p/'REPORT.json')['aggregates'],
        inner_curve_review_sha256=sha(p/'INNER_CHECKPOINT_REVIEW.json'),
        no_audit_certified_promotion_claim=True)],
    hypothesis='Change attention connectivity to a FIT-learned shared feature relation topology plus sample-conditioned bilinear edge weights and dedicated cross-level readout. No claim that absent topology explains earlier failures.',
    narrow_homology=dict(searched=['research/bold_search_20261002','research/afternoon_dream_20261001',
        'research/evening_dream_20261001','research/overnight_20261001'],
        terms=['T2G-Former','column graph','graph estimator','global feature graph','feature relation graph','node polarity','edge selection'],
        found_matching_implementation=False,entire_project_first_claim=False,
        known_related='Feature Attention, AMFormer top-k, graph/config DSL, teacher measurement and learned routes already exist. Do not rename per-sample QK attention as shared feature topology.'),
    finite_controls=[
        'Complete feature topology and frozen initial learned-column topology, same allocated tensors and FIT updates.',
        'Same actual initial frozen graph versus FIT-learned hard topology, declared sigmoid straight-through derivative.',
        'Separate learned diagonal bilinear relation and cross-level CLS readout from the topology effect.',
        'Optional same-aux numerical-PC with actual feedback ordering; raw22 independent dual and legal row-excluded FIT OOF Time offset.',
        'Actual samefold T2/forest and exact V33 historical controls; own-inner completed checkpoint freeze before blind outer.'
    ],
    required_engineering_checks=[
        'Normalized column-head/tail cosine topology, hard forward and declared STE derivative, diagonal/CLS-key pruning.',
        'Empty outgoing rows: explicit label-free fixed rule with logged fallback, never softmax over all masked illegal edges.',
        'Bilinear edge weights, masked probability mass, direction convention and hand-computed tiny aggregation.',
        'Frozen topology remains immutable; learned topology/edge weights/readout actually move.',
        'FIT-only normalization, actual FIT/query IDs, no query labels/statistics, grouping/permutation tolerance, save/load.',
        'Direct ignores NaN parent slots; Time initial T2 and old Iron exact; same tensor/init/FIT-budget controls.'
    ],
    restrictions=['Fixed small architecture; no width/head/depth/seed/epoch scan to rescue failed V33.',
        'Official training data only; random initialization; no author datasets or externally pretrained weights.',
        'Known reused development folds, related historical replay worlds and uncalibrated controller noise floor.',
        'Only actual own-inner feedback can order branches; no official/outer/original689 reward; no post-outer role/mix selection.'],
    actual_official_score=None,new_submission_created=False)
write(ROOT / 'RELATION_GRAPH_ORIGIN_PROPOSAL.json', proposal)
current = read(ROOT / 'CURRENT_PHASE.json')
current.update(status='all_training_completed_independent_audit_active',driver_alive=False,new_workers_training=0,
    queued_jobs=0,completed_jobs=86,failed_jobs=0,prior_root_reviewed_jobs=1659,
    active_audit=audit,latest_proposal='RELATION_GRAPH_ORIGIN_PROPOSAL.json',
    prior_audits=[],updated=proposal['created'])
write(ROOT / 'CURRENT_PHASE.json', current)
old = (ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8')
tail = old.split('监督本对话', 1)[1]
head = (
    '最新阶段覆盖：arithmetic_origin_v33已正常完成45inner+41unique blind、0trainingfail，driver14580正常结束不重启。'
    'root已亲读全部30新inner曲线/45指标、全部30新outer双metric和actualstrong差异/replay；独立完整audit40032 created1790925646.7148328已启动，source74d480dfcc7b01e97f616bd25ba0b9693ea03c15a6f37816c6484a782a8b0dac。'
    '优先当前controller snapshot后核对AUDIT_DRIVER创建时间/exe/cmdline/log/COMPLETED/FAILED，不重复启动。完整FIT-net/events重建尚在进行，不称86全部rootreview。'
    'inner两fold小正信号在inner冻结outer未转移：winner对strong[-.0004616521005,0,-.00366058474675]、mean-.00137407894909；对弱T2+.00024415不是strong gain。'
    'Time后期FIT涨inner跌，direct弱且FIT也混合，不能泛称仅overfit。实际numeric/secondstream/prompt梯度/参数路由变化、PCenergy下降、exp saturation/floor0；static/learnedterminal相同不宣传policy提升。'
    '等完整audit后root闭环解释/更新reviewed_jobs和registry，不改已freeze graph/epoch/mix或源码，不出新ZIP/不扫AMP参数。\n\n'
    'column_origin_v32独立audit31684正常完成86hash/FIT完整trajectory/net/memory/stat/saved inference exact，root全解释已落ROOT_CURVE_INTERPRETATION；winner对strong+.00197195/0/-.00623556、mean-.00142120424不推广。'
    '当前1659actualuniquejobs已rootreview含controls/refits不是1659算法；V33另86待完整audit/root关闭。所有已完成有限driver/audit不恢复，main及其他对话完全保护。\n\n'
    '最新RELATION_GRAPH_ORIGIN_PROPOSAL.json仅提案，完整source/check/freeze/训练未完成，不称在训。Primary T2G-Former3.1/3.2/4.2及作者t2g_former.py75-229/344-375已读，四本任务目录窄同构未找到共享feature topology实现，不冒全历史首次。'
    '下一短检查完成V33审计并落实有依据的新图机制：列head/tail归一化cosine共享hard sigmoid topology/STE、样本bilinear edge weights、跨层readout；同初始frozen topology及unmasked attention配对，raw22 direct/合法OOF Time/同aux PC。'
    '作者mask可能出现empty outgoing row，必须先正确无标签backoff/方向/概率质量/STE/gradient/graph运动/FITquery隔离/save-load/actual controls tiny检查，再独立freeze有限动态并行。'
    '不是普通QK Attention换名，不下载作者权重/数据、不扫失败超参；outer只冻结确认不作reward，原689继续封闭。当前full NN训练已完成，独立audit在执行，不把正常空闲当故障。\n\n'
)
supervisor = head + '监督本对话' + tail
(ROOT / 'SUPERVISOR.txt').write_text(supervisor, encoding='utf8')
auto = read(ROOT / 'AUTOMATION_UPDATE.json')
auto['prompt'] = supervisor
write(ROOT / 'AUTOMATION_UPDATE.json', auto)
print(dict(phase=current['phase'],status=current['status'],audit_identity=audit['identity'],root_reviewed=1659,next_model_implemented=False))
