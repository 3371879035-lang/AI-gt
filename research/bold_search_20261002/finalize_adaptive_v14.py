"""Record independently reviewed completion and a different, unimplemented origin."""
from datetime import datetime, timezone, timedelta
from common import ROOT, read, write, sha, alive

phase = ROOT / 'adaptive_origin_v14'
review = read(phase / 'FEEDBACK_REVIEW.json')
reviewed = read(phase / 'reviewed_jobs.json')
driver = read(phase / 'DRIVER.json')['identity']
if alive(driver):
    raise RuntimeError('Do not close a running stage')
if not review['all_checks_passed'] or review['completed_unique_jobs'] != 56:
    raise ValueError('Actual complete V14 independent review required')
if not reviewed['complete_source_bound_review'] or len(reviewed['reviewed']) != 56:
    raise ValueError('Complete reviewed job registry required')
registry = read(ROOT / 'PHASES_REVIEWED.json')
entry = dict(phase=str(phase), unique_RESULT_count=56, failed=0,
             feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
             reviewed_jobs_sha256=sha(phase / 'reviewed_jobs.json'))
registry['phases'] = [p for p in registry['phases'] if p['phase'] != str(phase)] + [entry]
total = sum(p['unique_RESULT_count'] for p in registry['phases'])
if total != 561:
    raise ValueError('Unexpected reviewed total')
registry.update(total_actual_unique_jobs=total, total_actual_unique_jobs_reviewed=total)
write(ROOT / 'PHASES_REVIEWED.json', registry)
now = datetime.now(timezone(timedelta(hours=8))).isoformat()
new_path = ROOT / 'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json'
proposal = dict(
    status='causal_proposal_not_implemented', implemented=False,
    engineering_checked=False, independently_frozen=False, training_started=False,
    created=now, mechanism='from-scratch differentiable oblivious decision tables',
    actual_negative_source=str(phase / 'FEEDBACK_REVIEW.json'),
    actual_negative_source_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
    paired_comparisons=review['paired_comparisons'],
    evidence=[
        'All three adaptive branches genuinely updated trainable state; ordinary and SAM historical controls reproduced.',
        'ASAM reduced the measured neighborhood loss increase without stable gain over actual strong matched local parents.',
        'Third development fold selected step zero for every adaptive branch; no new gain there.',
        'This rejects promotion of this recipe, not every flatness method or every neural architecture.',
    ],
    change='Learn conditional partitions, sparse feature routing and leaf responses instead of further modifying the old GELU optimizer geometry.',
    primary_sources=[
        dict(url='https://arxiv.org/abs/1909.06312', title='Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data'),
        dict(url='https://arxiv.org/html/1909.06312', read_sections=['3.1', '3.2', '3.3']),
        dict(url='https://github.com/Qwicen/node', role='author implementation reference; no pretrained weights'),
    ],
    literature_derived_design=[
        'One feature selector and threshold per tree depth, shared across nodes at that depth.',
        'Entmax-1.5 feature selector and two-class comparison; Cartesian choice probabilities weight trainable leaf responses.',
        'FIT-only preprocessing and threshold/scale initialization. A hierarchical table consumes raw inputs and preceding table outputs.',
    ],
    finite_branches=[
        'Actual T2 and honest forest matched controls, unchanged.',
        'Paired fixed routing with trainable leaves versus learned routing/thresholds/leaves.',
        'Raw22 independent direct Time and direct dual targets; physically ignore T2 input slots.',
        'Legal T2 Time residual offset using row-excluded FIT predictions and same-FIT query teacher; old Iron unchanged.',
        'A finite hierarchical routing branch after actual inner feedback; do not sweep width/depth/seeds.',
    ],
    implementation_choices_not_yet_frozen=dict(
        table_count_and_depth='Cost-derived single fixed setting, not a parameter grid',
        objective='Original-unit target MAE with FIT-only normalization',
        optimization='Document differences from full author NODE training; do not claim exact paper reproduction',
        residual_start='Zero response yields exact T2, but routing movement must be measured after leaf updates',
    ),
    necessary_engineering_checks=[
        'Entmax simplex/sparsity/finite-difference gradients; binary comparison complement.',
        'Choice mass sums to one and matches explicit decision-table enumeration.',
        'Routing gradient and actual threshold/selector motion after leaf updates.',
        'Fixed-routing control has no trainable routing state.',
        'FIT initialization/normalization unchanged under query-feature or query-label perturbation.',
        'Direct ignores NaN T2 sentinels; residual preserves Iron and starts exactly at parent.',
        'Save/load exact prediction, true FIT/query ID exclusions and blind-refit source binding.',
    ],
    historical_homology=dict(
        scope='Only D:/AI+钢铁/research source/proposal files; no protected other directory access',
        query='oblivious|entmax|entmoid|neural decision ensemble|soft decision tree|differentiable tree',
        scoped_matches_found=False,
        prior_nonhomologous='CatBoost and honest forests already exist; they are not this end-to-end learned sparse routing experiment.',
        global_novelty_claim=False,
    ),
    boundaries=dict(
        official_train_only=True, external_weights_or_data=False, query_truth_in_fit=False,
        original689_in_exploration=False, official_score_reward=False,
        reused_development_folds=True, noise_floor_calibrated=False,
        own_inner_freeze_before_blind_outer=True, full_deployment_teacher_in_fold=False,
        fixed_grammar_not_full_Dream_RSI_or_RRSI=True,
    ),
    next_action='Implement, inspect primary equations, test, independently freeze, then finite resource-aware parallel training. No training has started for this origin.',
    scientific_promotion=False, new_submission_created=False,
)
write(new_path, proposal)
old = read(ROOT / 'ADAPTIVE_GEOMETRY_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted',
           completed_counts=dict(inner=30, unique_blind_outer=26, failed=0),
           feedback_review=str(phase / 'FEEDBACK_REVIEW.json'),
           feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
           scientific_promotion=False, driver_normal_ended=True)
write(ROOT / 'ADAPTIVE_GEOMETRY_PROPOSAL.json', old)
current = read(ROOT / 'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted', updated=now,
               actual_counts_at_handoff=dict(inner=30, unique_blind_outer=26, failed=0),
               completed_inner=30, completed_outer=26, failures=0,
               total_actual_unique_jobs_reviewed=total, driver_normal_ended=True,
               completed_review=str(phase / 'FEEDBACK_REVIEW.json'),
               next_independent_origin_proposal=str(new_path), next_cause_proposal=str(new_path),
               next_origin_real_training_started=False, scientific_promotion=False,
               new_submission_created=False)
write(ROOT / 'CURRENT_PHASE.json', current)
prefix = '''最新实测覆盖：adaptive_origin_v14正常完成30inner+26unique blind、0fail，driver31716正常结束，禁止重启。root已独立复核全部56source/data/model/prediction哈希、保存推理、双目标指标、实际同fold父子、所有新曲线和replay。六V12普通控制pred/ID/epoch/full CURVES exact，六V13 SAM控制所有数值轨迹exact（仅排除elapsed计时）。PRE_METRIC_GATE先于outer真值；当前561actual unique jobs已完成review，含controls/refits，不是561算法。ASAM continue对strong三折-0.002669/-0.009633/0，expand-0.002939/-0.011352/0，hidden-0.006465/-0.008104/0；确实减小neighborhood损失增幅但未稳定改善强父，第三折均step0。有限winner继承旧SAM，均值对strong-0.0033845531；不推广、不扫SAM/ASAM rho、eta、seed、epoch挽救失败。static/learned replay三个terminal相同，不宣传policy提升。

最新OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json是尚未实现的新表示提案，源码/检查/freeze/训练全部未完成。primary NODE论文3.1-3.3已读：每depth共享稀疏feature selector和阈值、二元entmax比较、叶响应及可选层间组合。从零训练官方FIT，不下载外部权重。窄查本目录研究源码未找到同构，但CatBoost/森林历史已存在，不声称全历史首次。下一次落实固定路由叶训练配对控制与可学routing、raw22独立direct Time/dual及合法T2 Time残差有限分支；小层间组合只能在真实inner反馈后排入，不扫宽度/深度种子。先正确代数、FIT-only初始化、entmax梯度/概率质量、routing实际运动、query扰动隔离、保存加载、direct忽略T2 NaNslots和residual oldIronexact检查，再独立freeze排队。使用真实row-excluded FIT OOF和same-FIT query teacher，不能把全量部署权重或V12 in-sample父冒OOF。当前没有新的比赛候选ZIP，下一线不能称正在训练。

'''
prior = (ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8')
marker = '监督本对话 D:\\AI+钢铁'
at = prior.find(marker)
if at < 0:
    raise ValueError('Persistent supervision contract missing')
prompt = prefix + prior[at:]
(ROOT / 'SUPERVISOR.txt').write_text(prompt, encoding='utf8')
automation = read(ROOT / 'AUTOMATION_UPDATE.json')
automation['prompt'] = prompt
write(ROOT / 'AUTOMATION_UPDATE.json', automation)
print(dict(phase='adaptive_origin_v14', complete=True, reviewed_unique_jobs=total,
           next_origin_implemented=False, scientific_promotion=False,
           automation_prompt_length=len(prompt)))
