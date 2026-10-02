"""Finalize actual numerical-embedding evidence and a distinct retrieval proposal."""
from datetime import datetime
from common import ROOT, read, write, sha, alive


def main():
    phase = ROOT / 'embedding_origin_v28'
    if not read(phase / 'AUDIT_COMPLETED.json')['complete']:
        raise RuntimeError('Independent audit incomplete')
    if any(alive(read(phase / name)['identity']) for name in ('DRIVER.json', 'AUDIT_DRIVER.json')):
        raise RuntimeError('Own driver or audit remains active')
    review = read(phase / 'FEEDBACK_REVIEW.json')
    curves = read(phase / 'REPRESENTATIVE_CURVES_REVIEW.json')
    if not review['all_checks_passed'] or review['completed_unique_jobs'] != 86:
        raise RuntimeError('Actual artifact evidence incomplete')
    if len(curves['all_neural_curves']) != 72 or not curves['all_actual_FIT_trajectories_and_tensors_exact']:
        raise RuntimeError('Complete neural trajectory audit missing')
    review.update(
        status='complete_independent_and_root_review_negative',
        promotion_requires_root_interpretation=False,
        root_interpretation_complete=True,
        root_interpretation={
            'scope': 'Actual same-fold local controls; reused development folds, not official scores or new untouched confirmation.',
            'learned_frequency_direct': 'Same initialization and update budget: learned versus fixed periodic MLP increases completed inner scores by 0.308509/0.414360/0.664460. It still loses to the affine-field MLP and the stronger actual T2/forest. This is a real weak-control representation benefit, not a promotable candidate.',
            'learned_frequency_Time': 'Completed inner changes versus fixed periodic MLP are -0.009748/-0.005141/-0.079375. Fixed and learned MLP select 20/0/20 updates; their nonzero frozen outer versions all lose to stronger actual controls.',
            'predictive_coding': 'Same initialized tensors, reconstruction supervision and updates. Direct PC minus Attention frozen outer changes are +0.02174747955/+0.20034044154/+0.36144394967, but PC still loses to stronger actual T2/forest by 0.415131/0.735078/0.613687. Time Attention and PC both select zero updates in every fold. Query-time reconstruction-energy reduction is real, not proof of better generalization.',
            'curves': 'All three Time Attention curves rise in FIT to 97.07-97.16 while completed inner falls to 95.69-95.96. Time PC FIT rises to 97.04-97.18 while inner falls to 95.58-95.94. These branches show a widening FIT-selection gap. Direct branches improve FIT and inner during the measured budget but still fail stronger controls; not all weakness is proved to be overfitting.',
            'implementation': 'All 86 source/data/model/prediction hashes, saved inference and dual-target metrics audited. All 72 neural inner/outer FIT trajectories, events and selected network tensors rebuilt exactly. Frequency, embedding, Attention and PC states actually move; new point floor fraction is zero. Six actual V25 full trajectories and six historical forest controls match exactly; actual T2 outer controls exact.',
            'winner': 'Inner-selected three-fold winner mean versus actual stronger historical controls is -0.009317495831799269. Dev1 inherits the old forest. No new improvement or new competition ZIP.',
            'policy': 'Own-fold Bayesian feedback really orders four initially unseen Attention/PC origin branches. Static and learned replay terminal best is identical for all three observed trees. All branches protected until finite exhaustion; no learned stop or demonstrated policy uplift.',
            'decision': 'Retire this actual periodic recipe; do not rescue it with frequency dimensions, initialization scales, width, seeds or epoch sweeps. Change which training examples and target evidence the model can retrieve, using explicit matched controls.',
            'unproven_hypotheses': ['A dynamic learned-key neighborhood can outperform fixed raw-neighbor context', 'A key-difference value adjustment can transfer reference labels more accurately'],
        },
        root_reviewed_at=datetime.now().astimezone().isoformat(),
        scientific_promotion=False,
        new_submission_created=False,
    )
    write(phase / 'FEEDBACK_REVIEW.json', review)
    registry = read(ROOT / 'PHASES_REVIEWED.json')
    registry['phases'] = [r for r in registry['phases'] if r['phase'] != str(phase)]
    registry['phases'].append(dict(phase=str(phase), unique_RESULT_count=86, failed=0,
                                  feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
                                  reviewed_jobs_sha256=sha(phase / 'reviewed_jobs.json')))
    count = sum(r['unique_RESULT_count'] for r in registry['phases'])
    registry.update(total_actual_unique_jobs=count, total_actual_unique_jobs_reviewed=count)
    write(ROOT / 'PHASES_REVIEWED.json', registry)
    old = read(ROOT / 'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json')
    old.update(status='completed_independent_root_review_negative',
               feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
               next_action='Retire this actual periodic recipe. Implement the distinct learned-support retrieval proposal after historical and numerical checks.')
    write(ROOT / 'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json', old)

    historical = [
        ROOT.parent / 'context_dream_20261001/context_model.py',
        ROOT.parent / 'evening_dream_20261001/local_context_v12/local_context_model.py',
        ROOT.parent / 'evening_dream_20261001/channel_context_v15/channel_context_model.py',
    ]
    homology = dict(
        scope='Narrow source inspection in this task and its context/afternoon/evening histories, not project-wide novelty.',
        inspected=[dict(source=str(p), source_sha256=sha(p)) for p in historical],
        old_raw_retrieval='context_model.py references() selects raw standardized-space neighbors before trainable context attention; label-bearing row keys plus dot attention and diagonal raw metric do not learn the candidate-set search.',
        old_local_context='LocalModel uses neighbors(qa,ma,32) before trained qkey/mkey dot scores. LocalNet combines support innovations, key-state values or a local weighted regression; prior context/PC mechanisms are real and mostly negative, not absent.',
        related_RFM='Full PSD metric regression exists and failed; adding another kernel metric update is not a new retrieval architecture.',
        required_distinction='Shared label-free key encoder determines actual top-k from the complete legal FIT memory; its learned geometry can change the selected support set. A query-minus-reference key value adjustment is tested separately from label-only values.',
        narrow_pattern_search_new_exact_implementation_found=False,
        do_not_reopen_plain_retrieval_attention_under_new_paper_name=True,
        no_project_wide_first_claim=True,
    )
    write(ROOT / 'LEARNED_SUPPORT_RETRIEVAL_HOMOLOGY.json', homology)
    proposal = dict(
        id='learned_support_retrieval_origin_v29',
        status='proposal_only_source_checks_freeze_training_not_implemented',
        parent_actual_review=str(phase / 'FEEDBACK_REVIEW.json'),
        parent_actual_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
        homology=str(ROOT / 'LEARNED_SUPPORT_RETRIEVAL_HOMOLOGY.json'),
        primary_sources=[
            dict(title='TabR: Tabular Deep Learning Meets Nearest Neighbors in 2023', url='https://arxiv.org/pdf/2307.14338', inspected='Section3.2 equations4-5, AppendixA.1 and A.3: shared-key L2 similarity, target exclusion and key-difference value adjustment.'),
            dict(title='Author implementation', url='https://github.com/yandex-research/tabular-dl-tabr/blob/main/bin/tabr.py', inspected='Lines148-175 label-free encode,235-284 neighbor search/exclusion/L2 scores/value correction. No external weights or author training configuration used.'),
        ],
        hypothesis='V28 only re-encodes each row and still loses stronger controls. Change the accessible FIT support: a shared label-free learned key can relocate the actual neighbor set during training, while a key-difference correction can modify label transfer. This does not establish that fixed support caused prior failures.',
        mechanism={
            'memory': 'Only real current-FIT official features and targets. Shared key k(x), softmax of negative squared key distances over actual top-k FIT indices. The support search is discrete; selected similarities and values receive gradients, not the top-k index operation.',
            'values': 'Trainable target embedding plus a small function of k(query)-k(reference), then aggregate into the query state. Test label-only versus difference-corrected values with matched initial tensors and training budget.',
            'support_control': 'Dynamic learned-key top-k versus the same initial key-space neighbor indices frozen throughout training; both use current trained keys in similarities/values. Measure actual neighbor turnover and key movement. An input-only control uses the same row encoder and predictor budget.',
            'origin': 'Raw22 independent direct dual and Time residual with actual lawful row-excluded T2 FIT OOF and same-FIT query teacher. Old Iron exact. No parent channels enter the learned retrieval metric; Time parent is output offset only.',
            'risk': 'Original-unit FIT MAE normalized by FIT target means. No artificial labels, pair interpolation or external weights. Fix compact width and context size before actual FIT; no seed/width/context/epoch sweep.',
            'label_boundary': 'Keys and selected indices must not depend on target values. Every FIT training/evaluation row excludes its own memory row by actual ID. All held-out query IDs absent from the entire memory and upstream teacher FIT. Other FIT labels remain lawful training supervision; this is not the previous episode-level support-teacher honesty protocol.',
            'FIT_metric': 'Training scores must use leave-self-out inference; never include the same row label in its own context. Duplicate features do not bypass actual-ID exclusion.',
            'preprocessing': 'FIT-only continuous stats and category vocabulary; unseen category sentinel. Direct physically ignores parent NaN slots. Query grouping must not alter normalization, search, memory or predictions.',
            'controller': 'Actual strongest same-fold T2/forest and exact historical controls, own-inner feedback only. Freeze graph/config/completed checkpoint before blind outer. Do not reward outer or official scores, and do not reopen original689.',
        },
        required_tests=['Shared-key squared-distance values and derivatives', 'Index search matches dense exact top-k and changes after real learned key update', 'Matched initial function and exposure for fixed/dynamic support', 'Memory keys/search invariant to FIT label perturbation', 'Actual-ID self exclusion including duplicate features', 'No query labels or query IDs in FIT memory/teachers', 'Key-difference branch has real gradient/value motion', 'Query-group and permutation invariance with explicit tie rule', 'FIT-only preprocessing and unseen category', 'Save-load and direct parent NaN blindness', 'Residual zero-delta/oldIron and actual historical trajectories'],
        limitations=['This is a bounded TabR-inspired CPU adaptation, not author benchmark or complete TabPFN reproduction.', 'FIT label context can overfit even with correct self exclusion.', 'Finite discrete support changes do not imply differentiable top-k.', 'Development folds reused; policy replay and controller noise-floor limitations unchanged.'],
        no_external_weights_or_data=True,
        no_new_model_training_now=True,
        no_new_candidate_or_submission=True,
        next_action='Recheck historical learned-support homology; implement and test the exact distinction, then independently freeze a finite dynamically parallel phase. Reject a true existing same implementation rather than rename it.',
    )
    write(ROOT / 'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json', proposal)
    current = read(ROOT / 'CURRENT_PHASE.json')
    current.update(status='completed_independent_root_review_negative', updated=datetime.now().astimezone().isoformat(),
                   actual_unique_jobs_completed=86, total_actual_unique_jobs_reviewed=count, audit_complete=True,
                   source_and_actual_FIT_reconstruction_valid=True,
                   feedback_review=str(phase / 'FEEDBACK_REVIEW.json'),
                   next_proposal=str(ROOT / 'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json'),
                   next_stage_implemented=False, new_model_training_now=False,
                   scientific_promotion=False, new_submission_created=False)
    write(ROOT / 'CURRENT_PHASE.json', current)
    tail = (ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8').split('监督本对话', 1)[1]
    head = (
        '最新实测覆盖：embedding_origin_v28正常完成45inner+41unique blind、0fail，driver32492和audit37980正常结束，不重启。'
        'root复核86source/data/model/pred/CURVES/STAGES哈希、保存推理/双metric，并独立重建全部72neural inner/outer完整FIT轨迹和最终tensors exact。'
        '六actualV25控制全轨迹、六历史森林及actualT2outer exact；PRE_METRIC_GATE先truth。'
        f'{count}actualuniquejob已review含controls/refits，不是{count}算法。\n\n'
        'Direct learned频率对同初始化fixed MLP inner+.308509/+.414360/+.664460，但仍不胜affine或strong父。'
        'PC对同初始化同aux Attention direct frozen outer+.021747/+.200340/+.361444，但仍对strong-.415131/-.735078/-.613687。'
        '全部Time Attention/PC选0；Time MLP20/0/20非零outer均负。Time FIT上涨而inner下跌，direct弱点不全是已证明过拟合。'
        '实际frequency/gradient/latent/functions更新且floor0；winner mean对strong-.009317495831799269，dev1继承forest，不推广不出ZIP。'
        'static/learnedterminal均同，不宣传policy提升，不扫频率dimension/init/seed/width/epoch。\n\n'
        '最新LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json仅提案，source/check/freeze/训练未做。'
        'Primary TabR3.2eq4-5/A.1/A.3及作者encode/search/exclusion/value源码已读。'
        '历史context/local-context是raw候选预选后trainable dot attention或local posterior，RFM也已做；禁止换名重开普通retrieval Attention。'
        '下一限定新机制：共享label-free learned key对整个合法FIT memory动态top-k，query-minus-reference key value修正；'
        'same-init固定初始key-neighbors/label-only/input-only必需controls，raw22独立dual及合法OOF Timeoffset。'
        'FIT每行实际ID排除self，查询全部从memory与teacher FIT缺席；key/search不读label，top-k索引不宣称可微。'
        '再审同构、代数/梯度/real邻居turnover/self-exclusion/duplicate/tie/querygroup/save-load/历史控制tests，再独立freeze动态并行。'
        '当前没有新模型在训，正常完成非故障；下一半小时落实合理新机制，仍22点验收。\n\n'
    )
    supervisor = head + '监督本对话' + tail
    (ROOT / 'SUPERVISOR.txt').write_text(supervisor, encoding='utf8')
    auto = read(ROOT / 'AUTOMATION_UPDATE.json')
    auto['prompt'] = supervisor
    write(ROOT / 'AUTOMATION_UPDATE.json', auto)
    publisher = ROOT / 'publish.py'
    source = publisher.read_text(encoding='utf8')
    if "'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json'" not in source:
        source = source.replace("AGG={", "AGG={'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json','LEARNED_SUPPORT_RETRIEVAL_HOMOLOGY.json',", 1)
        publisher.write_text(source, encoding='utf8')
    print(dict(root_review_complete=True, actual_unique_jobs_reviewed=count, new_candidate=False, next_stage='proposal_only'))


if __name__ == '__main__':
    main()
