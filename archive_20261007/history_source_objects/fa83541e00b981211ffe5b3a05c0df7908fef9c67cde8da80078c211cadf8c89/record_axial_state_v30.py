"""Record actual current processes and author-method scout; preserve other tasks."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'axial_origin_v30';prior=ROOT/'retrieval_origin_v29'
driver=read(phase/'DRIVER.json');session=read(phase/'SESSION.json');completed=(phase/'REPORT.json').exists()
if not alive(driver['identity']) and not completed:raise RuntimeError('Driver ended without report; inspect log')
if completed and not read(phase/'PRE_METRIC_GATE.json')['passed']:raise RuntimeError('Completion gate missing')
old_audit=read(prior/'AUDIT_DRIVER.json')
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',dict(
    searched_at=datetime.now().astimezone().isoformat(),external_source_read_only=True,
    no_external_models_data_download_or_package_install=True,
    authors_repositories=[
      dict(name='TabPFN-2.5',url='https://github.com/PriorLabs/TabPFN',primary_report='https://arxiv.org/html/2511.08667v2',
           mechanism='Feature/sample alternating attention; feature groups; learned thinking rows.',
           actual_status='Small independent official-FIT-from-scratch adaptation implemented,32checks/six actual FIT gates passed, frozen V30 completed39inner+35blind; independent full audit pending.'),
      dict(name='TabICL',url='https://github.com/soda-inria/tabicl',
           mechanism='Table embedding and in-context Transformer architecture.',
           actual_status='Author repository/readme read; released inference automatically downloads pretrained checkpoints, not used. Exact alternate mechanism requires primary source/homology review before any new run.'),
      dict(name='TabDPT',url='https://github.com/layer6ai-labs/TabDPT-inference',
           mechanism='In-context table inference; retrieval-based context is related to existing lines.',
           actual_status='Author repository read; not installed/run, no unverified benefit claimed; avoid renaming the current retrieval line.'),
      dict(name='GRANDE',url='https://github.com/s-marton/GRANDE',primary_report='https://arxiv.org/html/2309.17130v3',
           source_url='https://raw.githubusercontent.com/s-marton/GRANDE/master/GRANDE/GRANDE.py',
           inspected_source_sha256='53f58a980b751aca88ef61615d9e4b1904525952afcbed2678396c877f998064',
           inspected_lines='305-364 author hard feature selector, softsign+round STE, path product, leaf-dependent estimator weights.',
           mechanism='Hard axis-aligned non-oblivious trees, differentiable surrogate backward, learned per-instance leaf weights.',
           homology='Existing V15 NODE uses shared depth soft/entmax routing; existing forests fit greedily or use posterior topology. Narrow prior-source search did not find the exact joint hard routing plus leaf-weight implementation. No project-wide novelty claim.',
           actual_status='Primary equations/source read; independent next-origin proposal, implementation/tests/training not yet done.')],
    official_target_requested=96.53,official_target_used_for_training_or_reward=False,
    downloads_of_external_weights_or_data=0,new_official_score=None))
write(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json',dict(status='proposal_only_not_trained',
    primary_sources=['https://github.com/s-marton/GRANDE','https://arxiv.org/html/2309.17130v3'],
    source_sha256='53f58a980b751aca88ef61615d9e4b1904525952afcbed2678396c877f998064',
    rationale='Existing retrieval has active geometry/values but no strong-parent transfer. Add a different tree-biased function class in parallel, without treating soft NODE and hard gradient trees as identical.',
    mechanisms=['Hard one-field-per-node forward; softmax selector and softsign backward STE.',
       'Non-oblivious binary tree path products and jointly optimized leaf responses.',
       'Same-initialization fixed routing versus trained routing; uniform/global versus leaf-conditioned estimator weights.',
       'Raw22 independent dual and legal OOF Time-output-offset; raw support features only, no external weights.'],
    required_checks=['Dense hard paths equal scalar traversal, path mass one, one-hot forward exact.',
       'Analytic declared surrogate gradients; do not assert they equal numerical derivatives of the hard forward.',
       'Actual split feature/threshold/leaf/weight changes and matched budgets.',
       'FIT-only transforms, query-label exclusion, saved inference, direct NaN-parent blindness, old Iron exact.',
       'Actual T2/forest controls and historical soft NODE compared where provenance can be bound.'],
    retired_tuning='No existing failed NODE tree-count/depth/seed/epoch sweep.',
    limitations=['STE is a biased gradient surrogate, not exact differentiation of hard routing.',
       'Author classification benchmark or README regression claim does not establish this competition gain.',
       'Finite local adaptation would not reproduce the entire author training system.']))
count=read(ROOT/'PHASES_REVIEWED.json')['total_actual_unique_jobs_reviewed']
write(ROOT/'CURRENT_PHASE.json',dict(phase='axial_origin_v30',controller=str(phase/'controller.py'),
    status='completed_pending_independent_audit' if completed else 'frozen_finite_training_started',updated=datetime.now().astimezone().isoformat(),
    driver_identity=driver['identity'],frozen_session_sha256=sha(phase/'SESSION.json'),
    model_source_sha256=session['sources']['axial_model.py'],engineering_tests=read(phase/'TESTS.json'),
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_reviewed_actual_jobs=count,prior_retrieval_unique_jobs_completed=86,prior_retrieval_full_audit_complete=(prior/'AUDIT_COMPLETED.json').exists(),
    side_audit=dict(phase='retrieval_origin_v29',identity=old_audit['identity'],alive=alive(old_audit['identity'])),
    new_model_training_now=not completed,scientific_promotion=False,new_submission_created=False,
    next_distinct_proposal=str(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json')))
proposal=read(ROOT/'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json');proposal.update(status='completed_pending_independent_audit' if completed else 'independently_frozen_finite_training_started',driver_identity=driver['identity'],no_new_model_training_now=completed)
write(ROOT/'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json',proposal)
tail=(ROOT/'SUPERVISOR.txt').read_text().split('监督本对话',1)[1]
head=(
    '最新阶段覆盖：axial_origin_v30已完成39inner+35unique blind、0fail，driver正常结束不重启。优先该controller.py snapshot，核对本任务DRIVER身份/日志/RESULT/FAILED，不重复。'
    f"实际driver{driver['identity']['pid']} created{driver['identity']['created']}，source98ceec5a442f974758a655a3a69e775305b86602c2eef0ea0e6e5b9e8dfd072b，"
    '32工程checks与6actualFIT四机制配对gates已通过。PRE_METRIC_GATE先truth；完整独立FIT重建尚未完成，不把74任务称rootfullreview或提交候选。不改snapshot。\n\n'
    '新实际机制：独立从零实现9group cell-grid，7个3continuous字段组+category+maskedtarget；两个block交替feature/sample Attention。'
    '支持行与4个thinking latent行只读支持/思考行，每个query只读该context和自身，禁止query间传播。'
    'feature-only/alternating/alternating-thinking/同aux-thinking-PC，raw22 directdual与legalOOFTimeoffset，oldIronexact。'
    'PC只对numeric state做两次decoder能量修正，query无标签；sameinit/sharedaux和实际episode预算对照。'
    '320updates每次32FITquery+96disjointFITsupport，FITquery目标不进入support；contextlabels为raw官方target，不是OOF residual或teacherfeatures。'
    '全FIT归一化/目标mean用于普通训练，不能称端到端episode教师honesty或foundationpretraining。'
    'FITscore按64canonical querychunks排除整块ID；外部query全部不在FITmemory，两个冻结FITpanels使预测querygroupinvariant。'
    '所有tensors同初始化但disabled modules不是额外activecapacity；PC内部state有初始不同；不是 releasedTabPFN2.5/外部syntheticpriors或其权重。\n\n'
    'V29已完成45inner+41blind、0workerFAILED。旧driver4608与记录worker消失，stderr空、无DRIVER_FAILED，原因未知；'
    'root核对所有记录身份均死后保留7无RESULT中断目录/log及原lock，不重训22已完成refit，仅补19未完成，RECOVERY_COMPLETED记证。'
    '不恢复4608或43332；冻结source/graph/epoch不变，PRE_METRIC_GATE先truth，REPORT winner均值对strong-.00462955894，不推广。'
    f"V29独立audit{old_audit['identity']['pid']}已启动，检查AUDIT_DRIVER/log/COMPLETED/FAILED只一次，不重复。"
    'audit仍未完整结束则不能把86加到reviewed；完成后root亲读全部feedback/代表完整curves/父子/replay，再finalize登记。'
    'V29Time仅dev0选20，其余0；direct PC在三fold只胜非PC弱控，约+.0749/+.0181/+.0320，未胜actualV28/strong。'
    'static/learnedterminal相同，不宣传policyuplift；拒绝contextsize/keywidth/seed/epoch挽救该配方。\n\n'
    'V30完成后先gate/hash/保存推理，再独立完整FIT trajectory+tensors/episodes/memory审计；audit_axial_v30.py和launcher需按实际存在确认。'
    'FITmetric必须fit_values()+memory_y的canonicalchunk排除，不能predict(FIT)包含同标签。'
    '亲读完整训练selection间隙、row/field/label/thinking梯度、thinkingstate、PCenergy、floor、匹配更强本地祖先与真实replay。'
    '原689不进入reward，开发fold重用明示。Bayesian仅owninner排序两个protectedPC未知机制，finiteexhaustion不是learnedstop，不冒完整论文。\n\n'
    'GITHUB_METHOD_SCOUT已亲读作者TabPFN/TabICL/TabDPT/GRANDE。GRADIENT_HARD_TREE_ORIGIN_PROPOSAL仍proposalonly，'
    '尚未实现/check/freeze/train，不能说在训。GRANDE primary3.1-3.3及作者source305-364已读：hardonehot+roundSTE、softsignbackward、非oblivious路径、按激活leaf的instancewiseweight。'
    '与旧V15soft/entmaxNODE不同；下一可并行这条真正不同线，先窄同构审核与forwardhard/declaredsurrogategradient/pathmass/actualmovement/隔离tests再独立freeze。'
    'STE不是真hardforward导数；不使用externalweights/data，不扫旧NODEcount/depth/seed/epoch。\n\n')
supervisor=head+'监督本对话'+tail;(ROOT/'SUPERVISOR.txt').write_text(supervisor,encoding='utf8')
auto=read(ROOT/'AUTOMATION_UPDATE.json');auto['prompt']=supervisor;write(ROOT/'AUTOMATION_UPDATE.json',auto)
publisher=ROOT/'publish.py';s=publisher.read_text()
s=s.replace("'learned_retrieval_v29'):","'learned_retrieval_v29','axial_context_v30'):")
s=s.replace("'learned_retrieval_v29') and", "'learned_retrieval_v29','axial_context_v30') and")
s=s.replace("'retrieval_origin_v29'):","'retrieval_origin_v29','axial_origin_v30'):")
if "'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json'" not in s:s=s.replace('AGG={',"AGG={'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json',",1)
publisher.write_text(s,encoding='utf8')
print(dict(driver_verified=True,current_phase='axial_origin_v30',prior_reviewed=count,prior_v29_audit_alive=alive(old_audit['identity']),new_submission=False))
