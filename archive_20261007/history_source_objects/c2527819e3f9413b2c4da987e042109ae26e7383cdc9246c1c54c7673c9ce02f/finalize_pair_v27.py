"""Record independently reconstructed pair-risk evidence and a distinct proposal."""
from datetime import datetime
from common import ROOT, read, write, sha, alive


def main():
    phase = ROOT / 'pair_origin_v27'
    if not read(phase / 'AUDIT_COMPLETED.json')['complete']:
        raise RuntimeError('Independent audit incomplete')
    if alive(read(phase / 'DRIVER.json')['identity']) or alive(read(phase / 'AUDIT_DRIVER.json')['identity']):
        raise RuntimeError('Finite driver/audit still active')
    review = read(phase / 'FEEDBACK_REVIEW.json')
    if not review['all_checks_passed'] or review['completed_unique_jobs'] != 50:
        raise RuntimeError('Source-bound evidence incomplete')
    outer = read(phase / 'OUTER_REVIEW.json')
    # This interpretation is recorded after all metrics and full trajectories
    # have been reconstructed. It changes no graph, checkpoint or reward.
    review.update(
        promotion_requires_root_interpretation=False,
        root_interpretation_complete=True,
        root_interpretation={
            'scope': 'Actual same-fold local controls only; development folds repeatedly reused.',
            'warm_risk': 'Completed mixup continue has marginally better inner scores than ordinary continuation in three folds, but all frozen outer versions are negative versus the stronger actual T2/forest. Expand has mixed completed-inner effects and all three frozen outer effects remain negative.',
            'independent_origin': 'Mixup reduces both completed FIT and inner scores versus the exact ordinary uniform-GLU control. This is not evidence that overfitting alone caused its weakness.',
            'initialization_and_updates': 'Nine actual ordinary inner control trajectories match V12/V25 exactly. Same capacity, initialization and optimizer-update budgets; interpolation endpoint objective/gradient checks passed before freeze.',
            'implementation': 'All 50 source/data/model/prediction hashes and metrics checked. All 36 neural inner/outer FIT trajectories and final tensors independently rebuilt exactly. New models have real gradient, function/state motion and FIT-only partner events; no sampled category changes, no new point-floor activation.',
            'pair_magnitude': 'Mixed raw RMS is dominated by feature units and is not a physical distance or proof of the failure cause. Category-compatible interpolation need not follow a real furnace manifold.',
            'winner': 'Dev0 winner is an inherited forest. Dev1/dev2 new inner-selected versions lose on frozen outer. Mean -0.0025884696857948106 versus actual stronger historical controls, not a new improvement.',
            'policy': 'Own-fold feedback actually orders the two initially unseen risk/origin arms. Static and learned replay terminal best agree in all three observed historical views; no demonstrated policy uplift. Finite grammar exhaustion is not learned stopping.',
            'decision': 'Do not promote or export this failed recipe; do not sweep alpha, seeds, epochs or topology width to rescue it. Change the numerical representation next.',
            'hypotheses_not_proven': ['Interpolation imposed an incorrect linear residual bias', 'Learned feature encoding can overcome the independent origin weakness'],
        },
        metadata_correction={
            'field': 'initial_direct_origin_actual_raw_and_rank_uniform_controls_protected',
            'explanation': 'Template label in policy DECISION files is inaccurate: V27 has actual ordinary raw uniform GLU controls, no rank direct control. Actual job/config/data bindings and protected initial arms are unchanged; frozen decision records retained as evidence.',
            'not_scientific_or_reward_change': True,
        },
        root_reviewed_at=datetime.now().astimezone().isoformat(),
        scientific_promotion=False,
        new_submission_created=False,
    )
    write(phase / 'FEEDBACK_REVIEW.json', review)
    registry = read(ROOT / 'PHASES_REVIEWED.json')
    registry['phases'] = [r for r in registry['phases'] if r['phase'] != str(phase)]
    registry['phases'].append(dict(
        phase=str(phase), unique_RESULT_count=50, failed=0,
        feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
        reviewed_jobs_sha256=sha(phase / 'reviewed_jobs.json'),
    ))
    count = sum(r['unique_RESULT_count'] for r in registry['phases'])
    registry['total_actual_unique_jobs'] = count
    registry['total_actual_unique_jobs_reviewed'] = count
    write(ROOT / 'PHASES_REVIEWED.json', registry)
    old_proposal = read(ROOT / 'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json')
    old_proposal.update(status='completed_independent_review_negative',
                        feedback_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
                        next_action='Retire this actual interpolation-risk recipe. Implement the distinct trainable numerical-embedding proposal after historical homology and engineering gates.')
    write(ROOT / 'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json', old_proposal)

    historical_fourier = ROOT.parent / 'overnight_20260930/canonical_source/source/work/massdream_rrsi_v2_20260926/learners.py'
    historical_fields = ROOT / 'structured_fields_v3/model.py'
    homology = dict(
        scope='Narrow own bold/afternoon/evening/overnight_20260930 source search, not global novelty.',
        search_terms=['periodic', 'sinusoidal', 'fourier', 'numerical embeddings', 'piecewise linear embedding', 'PLR', 'frequency'],
        prior_fixed_fourier=dict(source=str(historical_fourier), source_sha256=sha(historical_fourier),
                                 mechanism='Fixed standardized [z, sin(z), cos(z)] coordinate expansion, no FIT-trained per-feature frequency matrix.'),
        prior_numerical_fields=dict(source=str(historical_fields), source_sha256=sha(historical_fields),
                                    mechanism='FIT quantile spline/field representation and pairwise modules already exist. Do not reopen plain PLE or spline coordinates under another name.'),
        pending_scope='FIT-learned per-continuous-feature frequency vectors and feature-specific projection before interaction; fixed-frequency matched control required.',
        implemented_trainable_periodic_source_found=False,
        no_claim_of_project_wide_first=True,
    )
    write(ROOT / 'NUMERICAL_EMBEDDING_HOMOLOGY.json', homology)
    proposal = dict(
        id='trainable_numerical_embedding_origin_v28',
        status='proposal_only_source_checks_freeze_training_not_implemented',
        parent_actual_review=str(phase / 'FEEDBACK_REVIEW.json'),
        parent_actual_review_sha256=sha(phase / 'FEEDBACK_REVIEW.json'),
        actual_negative_evidence=review['paired_comparisons'],
        homology=str(ROOT / 'NUMERICAL_EMBEDDING_HOMOLOGY.json'),
        primary_sources=[dict(
            title='On Embeddings for Numerical Features in Tabular Deep Learning',
            url='https://arxiv.org/html/2203.05556v4',
            inspected='Sections3.1/3.3/3.4: independent per-feature embedding; learned frequency coefficients and periodic-linear-ReLU composition.',
        ), dict(
            title='Author implementation of periodic numerical embeddings',
            url='https://raw.githubusercontent.com/yandex-research/rtdl-num-embeddings/main/package/rtdl_num_embeddings.py',
            inspected='_Periodic lines131-159 and PeriodicEmbeddings lines197-284; per-feature linear projection for non-lite version.',
        )],
        hypothesis='Previous interpolation reduces FIT memorization without a transferable improvement, and cold ordinary/mixed GLU origins remain weak. Change how continuous coordinates enter the model: independently learned periodic resolutions may represent scalar-dependent functions more efficiently. This does not prove fixed scalar encoding caused the failure.',
        equation='For each continuous feature i: u_i=concat(cos(2*pi*c_i*z_i),sin(2*pi*c_i*z_i)); h_i=ReLU(W_i*u_i+b_i). Frequencies c_i and W_i are learned only on FIT. No feature mixing before u_i. spout_no is categorical, not periodic.',
        protocol={
            'representations': 'Same initialization of per-field frequencies and projections for matched frozen-frequency vs FIT-learned-frequency models. A per-field affine-ReLU control establishes whether benefit comes from learning frequency rather than just more coordinates.',
            'backbones': 'One compact flattened MLP control, feature-token Attention, and Attention plus latent predictive-coding reconstruction. This is a finite structural comparison, not a width/depth grid; do not retain a mechanism if its actual matched feedback is negative.',
            'origins': 'raw22 independent direct dual plus actual legal row-excluded OOF-T2 Time offset. Keep old Iron exact in residual branches; zero correction reproduces actual T2. Do not use V12 in-sample warm parent as OOF.',
            'preprocessing': 'FIT-only continuous mean/std with constants handled; categorical FIT vocabulary and explicit unknown category behavior. Query batching does not change stats or embeddings. Frozen source/data/real row identities required.',
            'risk': 'Original-unit MAE normalized by FIT target means on actual official FIT rows, no interpolation and no artificial labels. PC uses only lawful FIT feature reconstruction and query-time features without query target.',
            'capacity': 'Fix frequency dimension and init scale once before official FIT, with no sigma/frequency/seed/epoch sweep. Primary paper tunes these; this experiment is a bounded adaptation, not an author benchmark reproduction.',
            'feedback': 'Strong actual same-fold T2/forest plus exact old ordinary controls; own-inner feedback orders unobserved finite representation/origin arms. Freeze graph/config/completed checkpoint before label-blind outer. No outer/official/original689 reward.',
            'tests': ['Analytic periodic values and frequency/input derivatives', 'Per-field isolation and distinct field-specific projections', 'Same initial function/capacity and exposure for fixed/learned frequencies', 'Real FIT frequency and functional movement', 'Categorical/constant/tail behavior', 'FIT-only normalization and query group/label isolation', 'Save/load and direct parent NaN blindness', 'Residual oldIron/zero-delta exact and actual historical control trajectories'],
        },
        external_weights_or_data_used=False,
        no_tabpfn_2_5_weights=True,
        no_paper_benchmark_scores_claimed=True,
        no_promotion_or_submission=True,
        next_action='Review numerical field history to reject a true same implementation if found; implement equations/tests, actual short gates, independently freeze and dynamically queue a bounded phase.',
    )
    write(ROOT / 'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json', proposal)
    current = read(ROOT / 'CURRENT_PHASE.json')
    current.update(status='completed_independent_root_review_negative',
                   updated=datetime.now().astimezone().isoformat(),
                   actual_unique_jobs_completed=50, total_actual_unique_jobs_reviewed=count,
                   audit_complete=True, source_and_actual_FIT_reconstruction_valid=True,
                   feedback_review=str(phase / 'FEEDBACK_REVIEW.json'),
                   next_proposal=str(ROOT / 'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json'),
                   next_stage_implemented=False, new_model_training_now=False,
                   scientific_promotion=False, new_submission_created=False)
    write(ROOT / 'CURRENT_PHASE.json', current)
    tail=(ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8').split('监督本对话',1)[1]
    head=('最新实测覆盖：pair_origin_v27正常完成27inner+23unique blind、0fail，driver40088和audit6148正常结束，不重启。'
          'root独立复核50source/data/model/pred/curves哈希、saved推理/双metric，重建36neural inner/outer完整FIT轨迹和最终tensors exact。'
          '九actualV12/V25普通inner fullcurves、三个V25events、六历史森林和actualT2outer exact；PRE_METRIC_GATE先truth。'
          f'{count}actualuniquejob已review含controls/refits，不是{count}算法。\n\n'
          'Warm mixup完成inner对ordinary略好但全三fold冻结outer均负；expand有mixed inner且outer仍负。'
          '独立mixup FIT94.04-94.16/inner93.63-93.88，两者都低于ordinary；不是已证明仅过拟合。'
          '实际pair/梯度/状态/函数变化、category保留、frozenreference不动、newfloor0，非实现失效。'
          'winner mean对strong-.0025884696857948106，dev0仅继承forest；不推广、不出ZIP、不扫alpha/epoch/seed。'
          'static/learnedterminal全同不宣称policy提升；DECISION中raw/rank protected模板标签已在review澄清无rank控制，冻结记录不改。\n\n'
          '最新NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json仅提案，source/check/freeze/训练尚未做。'
          'Primary论文3.1/3.3/3.4及作者_Periodic/PeriodicEmbeddings源码已读。'
          '下一改变为FIT学习每continuous字段频率+独立Periodic-Linear-ReLU投影，fixed-frequency同初始化/预算控制及affine field控制必需；'
          'raw22 independentdual和合法OOF T2 Timeoffset，MLP/Attention/Attention-PC有限机制。'
          '历史已有fixed[z,sin(z),cos(z)]和field spline/PLE，禁止换名重开或冒全历史首创。'
          '先再审同构、公式/梯度/字段隔离/FIT频率运动/category/query隔离/save-load/旧控制tests，再独立freeze动态并行。'
          '频率维度/init scale固定不扫参数，不使用外部权重，收益仅待证假说。当前无新模型在训，正常完成不是故障；下一短检查落实合理新表示，仍22点验收。\n\n')
    supervisor=head+'监督本对话'+tail
    (ROOT/'SUPERVISOR.txt').write_text(supervisor,encoding='utf8')
    auto=read(ROOT/'AUTOMATION_UPDATE.json')
    auto['prompt']=supervisor
    write(ROOT/'AUTOMATION_UPDATE.json',auto)
    publisher=ROOT/'publish.py'
    source=publisher.read_text(encoding='utf8')
    if "'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json'" not in source:
        source=source.replace("AGG={'GRAMMAR.json'", "AGG={'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json','NUMERICAL_EMBEDDING_HOMOLOGY.json','GRAMMAR.json'",1)
        publisher.write_text(source,encoding='utf8')
    print(dict(root_review_complete=True,actual_unique_jobs_reviewed=count,new_candidate=False,next_stage='proposal_only'))


if __name__=='__main__':
    main()
