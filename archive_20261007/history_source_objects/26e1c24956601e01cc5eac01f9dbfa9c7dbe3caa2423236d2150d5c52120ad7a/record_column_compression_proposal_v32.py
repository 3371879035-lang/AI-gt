"""Record a source-reviewed distinct next mechanism, not a trained model."""
from common import ROOT,read,write,sha,alive
phase=ROOT/'grande_origin_v31'
if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:raise ValueError('Completed negative mechanism evidence required')
records=[read(p) for p in sorted((phase/'results').glob('inner_G_*/RESULT.json'))]
if len(records)!=24:raise ValueError('Incomplete inner mechanism comparisons')
time=[r for r in records if r['config']['origin']=='time']
actual=[]
for r in records:
    cs=read(phase/'results'/r['id']/'CURVES.json');last=cs[-1]
    actual.append(dict(job=r['id'],source_sha256=r['sources']['grande_model.py'],selected=r['steps'],
        selected_inner=r['metrics'],complete_training=last['training'],complete_inner=last['selection'],
        feature_turnover=last['route_feature_turnover'],threshold_motion=last['threshold_RMS_movement'],
        leaf_motion=last['response_RMS_movement'],leaf_weight_motion=last['leaf_weight_RMS_movement'],floor_fraction=last['floor_fraction']))
write(phase/'INNER_PROGRESS_READ.json',dict(status='complete_inner_read_full_independent_audit_running',
    all_new_inner=actual,all_time_selected_zero=all(r['steps']==0 for r in time),
    gate_before_outer_truth=True,official_used=False,promotion=False,
    interpretation='Routing improves weak fixed direct controls, but all new Time choices0 and direct FIT/inner below strong parent; no new gain from inherited historical winner. No treecount/depth/lr/seed/step rescue.'))
proposal=dict(status='primary_source_reviewed_proposal_only_not_implemented',
    primary_sources=['https://github.com/soda-inria/tabicl','https://github.com/soda-inria/nanotabicl',
        'https://raw.githubusercontent.com/soda-inria/nanotabicl/main/model.py','https://arxiv.org/html/2602.11139v2'],
    inspected_primary_scope='TabICLv2 Section3,AppendixA.1/A.2; author minimal model26--51,70--106,126--136.',
    measured_causes=[dict(source=str(ROOT/'axial_origin_v30/ROOT_CURVE_INTERPRETATION.json'),
        fact='Small alternating feature/sample transformer did not beat strong local parent; direct FIT and inner are both weak, not proof merely overfitting.'),
        dict(source=str(phase/'INNER_PROGRESS_READ.json'),fact='Hard gradient trees have real .72--.78 direct feature turnover/leaf updates but direct underperforms and all Time choices0. Full trajectory audit still running.')],
    hypothesis='Test a different context representation: target-aware column-set encoding and explicit row compression before dataset-level ICL, rather than more alternating-grid layers or gradient tree parameters.',
    primitives=[
        'Repeated overlapping feature groups with original physical fields, not row/anonymous-ID positional time.',
        'Column induced attention: learned latent vectors aggregate only legal support rows, then broadcast back to support/query cells. Query never updates column memory.',
        'Per-row field attention plus learned CLS field tokens compress to fixed row state; then a separate ICL Transformer injects only support labels.',
        'QASSMax uses learned base(log context length) times bounded query modulation on attention queries. Same-initial-function plain attention/length-only/query-aware pairs.',
        'Raw22 independent dual and lawfulOOF Time outputoffset; initial zero-output Time exactT2 and oldIronexact; no external weights or synthetic pretraining.'
    ],
    historical_homology=dict(scope='Narrow four own task research directories',
        existing='V30 uses alternating cell grid; old local context encodes rows then label innovation. GP/ANOVA inducing FIT landmarks exist but are different from trainable column-set attention.',
        missing_in_search='No QASSMax or induced column-set attention implementation found. No entire-project novelty claim.'),
    planned_paired_mechanisms=['row-only compressed ICL versus target-aware induced columns',
        'same graph/base function plain attention versus length-only versus query-aware scaling',
        'retain Attention+PC opportunity only with same reconstruction exposure and explicit PC state correction'],
    before_training_required=['Correct induced attention/CLS tensor algebra and attention role masks.',
        'No query-to-context edges; FIT query labels excluded from all support, memory and normalizers according to declared episode convention.',
        'QASSMax analytic scaling/gradient and initial-function equality, actual trained scale/column/ICL movements.',
        'Category role/unknown handling, query-group invariance, actual IDs and directNaN/oldIron/save-load.',
        'Actual old source/fold controls exact, engineering checks, independent freeze, then own-inner feedback only and blind outer.'],
    limitations=['Official-only supervised adaptation has no broad prior pretraining; cannot equate its strength with released TabICLv2.',
        'Context-length formula benefits on other benchmarks do not prove this task improvement.',
        'Use fixed small CPU-feasible architecture and finite grammar, not a seed/layer/epoch sweep.',
        'No neural model for this next line has been implemented or queued yet.'],
    new_submission=False,official_target_is_not_training_reward=True)
write(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json',proposal)
scout=read(ROOT/'GITHUB_METHOD_SCOUT_20261002.json')
for r in scout['authors_repositories']:
    if r['name']=='TabICL':r.update(primary_report='https://arxiv.org/html/2602.11139v2',
        minimal_author_implementation='https://github.com/soda-inria/nanotabicl',
        actual_status='Author minimal source and equations inspected; distinct induced-column+row compression+QASSMax proposal saved; source/tests/freeze/training not done.')
    if r['name']=='GRANDE':r['actual_status']='Independent adaptation39inner+35blind complete,0fail; frozen winner only inherits strong parent, full independent trajectory audit running. No new candidate.'
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',scout)
current=read(ROOT/'CURRENT_PHASE.json');current.update(next_distinct_proposal=str(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json'),new_model_training_now=False,
    pending_audit=read(phase/'AUDIT_DRIVER.json'),new_candidate=False)
write(ROOT/'CURRENT_PHASE.json',current)
audit=read(phase/'AUDIT_DRIVER.json')
head=(f"最新实测覆盖：grande_origin_v31正常完成39inner+35unique blind、0fail，driver44676正常结束不重启。PRE_METRIC_GATE先blindhash/6V28全轨迹/6实际森林/T2再truth。"
    'root已亲读24新inner全部指标与6代表完整leaf曲线：learned路由比fixed direct有实际弱控收益，direct FIT/inner仍弱，所有新Time三fold选择0。'
    'winner对actualstrong均值0完全继承历史，不是新模型进步，不推广/不出ZIP、不扫treecount/depth/lr/seed/steps。'
    f"完整独立audit{audit['identity']['pid']} created{audit['identity']['created']}正在重建所有source/data/model/pred/CURVES/STAGES及FITnet/reference exact，检查AUDIT_DRIVER/log/COMPLETED/FAILED只一次，不重复；"
    '74尚不能加到rootreview总1499。正常完成audit不可恢复，审计错误先修/排除，别当模型失败。\n\n'
    '最新COLUMN_COMPRESSION_ORIGIN_PROPOSAL仅提案，源码/tests/freeze/训练均未做。下一次落实合理独立线，不恢复完成旧搜索：primary作者TabICLv2 Section3/A1/A2与NanoTabICL model26--51/70--106/126--136已读；'
    '改变为target-aware induced column-set encoding→CLS rowcompression→separateICL及QASSMax。不是V30增加层数、GP inducing landmark或普通单次retrieval改名。'
    '先窄同构审核和正确代数/role masks/initial-equality/QASSMax梯度/FIT-only actualcontrols/save-load/directNaN/oldIron tests，独立freeze有限CPU多线。'
    '当前仅审计在跑、下一NN未实现；不能称TabICLv2在训或达到96.53。可与审计并行实现新线，不必等全结束，禁止externalweights/data/prior训练。'
    '保留Attention/PC机会但同aux预算要可比；primary新的Transformer结构潜力是假说，广泛预训练优势不能冒称官方FIT从零模型已有。\n\n')
path=ROOT/'SUPERVISOR.txt';path.write_text(head+path.read_text(),encoding='utf8')
auto=read(ROOT/'AUTOMATION_UPDATE.json');auto['prompt']=path.read_text();write(ROOT/'AUTOMATION_UPDATE.json',auto)
pub=ROOT/'publish.py';text=pub.read_text().replace('AGG={',"AGG={'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json',",1);pub.write_text(text,encoding='utf8')
print(dict(next_proposal=str(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json'),implementation_not_done=True,audit_alive=alive(audit['identity']),current_training=False))
