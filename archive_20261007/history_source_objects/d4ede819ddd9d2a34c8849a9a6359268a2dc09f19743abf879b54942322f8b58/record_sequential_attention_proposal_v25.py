"""Causal next-direction proposal, provisional until independent V24 audit ends."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'quantile_origin_v24';outer=read(phase/'OUTER_REVIEW.json');gate=read(phase/'PRE_METRIC_GATE.json')
if not gate['passed'] or not gate['actual_Gaussian_twelve_full_trajectories_exact']:raise ValueError('Actual paired gate')
if len(list((phase/'results').glob('inner_*/RESULT.json')))!=36 or len(list((phase/'results').glob('outer_*/RESULT.json')))!=32:raise ValueError('Complete finite stage required')
newnames=('Q_time_raw','Q_time_rank','Q_time_last','Q_time_median','Q_direct_rank')
cv={fold:{n:read(phase/'results'/f'inner_{n}_{fold}/CURVES.json') for n in newnames} for fold in ('dev0','dev1','dev2')}
inner=[dict(fold=fold,completed_FIT={n:cv[fold][n][-1]['training']['score'] for n in newnames},
    completed_inner={n:cv[fold][n][-1]['selection']['score'] for n in newnames},
    chosen={n:read(phase/'results'/f'inner_{n}_{fold}/RESULT.json')['steps'] for n in newnames}) for fold in cv]
proposal=dict(status='causal_proposal_pending_complete_V24_independent_audit',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,
    created=datetime.now().astimezone().isoformat(),mechanism='Sparse sequential feature-selection with shared GLU processing and accumulated decision states',
    actual_source=str(phase/'OUTER_REVIEW.json'),actual_source_sha256=sha(phase/'OUTER_REVIEW.json'),actual_pre_metric_gate_sha256=sha(phase/'PRE_METRIC_GATE.json'),
    independent_prior_audit_pending=True,evidence=[
    'V24 complete36inner+32blind,0trainingfail. Actual Gaussian12 full trajectories and six forests plus actualT2 gate passed before outer truth; full independent chain reconstruction audit running separately.',
    'All new Time raw/rank/mean/last/predictive median choose0 across3folds, despite real FIT latent/sigma/topology and function updates.',
    'New independent rank Laplace dual outer versus strong parent '+str([r['delta_vs_actual_previous_winner'] for r in outer['rows'] if r['role']=='Q_direct_rank'])+'. Neither changing likelihood nor decoding fixes the strong-parent gap.',
    'Gaussian raw/rank direct also remain weaker than strong local parent, so this is not evidence that switching Gaussian to absolute loss alone will solve representation.',
    'Repeated real structural changes have improved weak controls but not strong T2/forest. Do not continue posterior tau/treecount/depth/seed/sweep/likelihood-parameter edits.',
    'Own-fold learned/static finite replay same terminal; finite grammar exhaustion is not learned stop. Original689 sealed, devfolds reused explicitly.'
    ],inner_curves=inner,
    hypothesis_not_proven='Joint gradient-trained sample-conditioned sparse masks with feedback from preceding decision states may express feature conjunctions more efficiently than smooth tree posterior routes. A reuse prior changes cross-step feature allocation. Neither relevant-feature sparsity nor improvement is established by current evidence.',
    primary_sources=[dict(title='TabNet: Attentive Interpretable Tabular Learning',url='https://arxiv.org/pdf/1908.07442',
       inspected=['TabNet for Tabular Learning pages3-5','Figure4 architecture','M[i]=sparsemax(P[i-1]*h_i(a[i-1]))','P[i]=product(gamma-M[j])','entropy mask penalty','sum ReLU decision state/GLU shared and step-specific transforms'],
       scope='Borrow sequential sparse attention and feature reuse prior, train from scratch on official ownFIT. Any standardized-input/LayerNorm/MAE adaptation must be declared; not complete author model or pretrained TabPFN.')],
    historical_homology=dict(scope='Narrow four own research directories, no global novelty claim',
      actual_existing=['V15 NODE learns sparse selectors per oblivious depth, with a tree leaf output table, not preceding-state conditional feature masks and accumulated decisions.',
      'Product/feature-field Attention, gated experts and PC histories exist; no claim Attention is untried.'],
      search_terms=['tabnet','attentive.transformer','sequential.attention'],matching_source_found=False,
      distinction='Instance-specific sequential masks depend on preceding hidden state and multiplicative prior reuse. Shared and step-specific GLUs process masked raw fields, sum decision states. Same processing with uniform masks and without reuse prior must expose whether mechanism actually helps.'),
    declared_protocol=dict(inputs='official22 continuous fields; ownFIT preprocessing frozen; direct physically ignoresNaNparent slots; legalOOFT2 onlyresidual offset',
      controls=['actualT2/strong forests','same initialization and processing with uniform masks','learned sparse masks without cross-step reuse prior','learned sparse masks with declared fixedgamma1.5 reuse prior'],
      branches=['raw22 independent direct dual','legitimateT2 Time residual with oldIronexact','uniform/sparse/reuse paired mechanisms; no width/depth/seed grid'],
      training='original-unit FIT MAE normalized by FIT-only target denominator; any entropy coefficient fixed beforefreeze; no NLL proxy as final objective',
      model='three fixed decision steps; shared GLU processing plus step-specific GLUs; one predetermined capacity and budget; from scratch',
      initialization='all paired controls share actual network initialization. Initial baseline and exact learned-mask controls audited; changes in masks/state and actual gradient paths recorded.',
      epoch_selection='owninner only chooses completed checkpoints; fixed never inspectsselection. Freeze config/checkpoint beforeblindouter',
      query='eval statistics frozen fromFIT only. Query batch composition must not alter prediction through train-mode normalization; no querylabel reconstruction',
      necessary_checks=['sparsemax projection simplex/KKT/translation invariance/autograd finite difference','reuse prior recursion and three-step state dependency',
      'paired same initialization/processing budget and no-reuse control','FIT-only scaler/normalization statistics and query grouping invariance',
      'selection/query target perturbation isolation, frozen ignoresselection','actual gradients and masks/function movement','save/load oldIronexact/directNaNblind',
      'actual historical strong control gate then label-blind outer']),
    no_external_data_or_weights=True,no_official_score_reward=True,no_query_truth_training=True,no_RL=True,
    new_submission_created=False,scientific_promotion=False,noise_floor_calibrated=False,
    next_action='Complete independent V24 audit and root curve interpretation first, repair invalid evidence if necessary. Then implement/tests/independentfreeze finite sequential neural mechanism, not another posterior parameter sweep.')
write(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json',proposal)
c=read(ROOT/'CURRENT_PHASE.json');audit=read(phase/'AUDIT_DRIVER.json')['identity']
c.update(status='training_complete_independent_full_chain_audit_running',completed_inner=36,completed_outer=32,failures=[],driver_normal_ended=True,
    audit_driver=audit,audit_alive=alive(audit),next_origin_real_training_started=False,
    next_independent_origin_proposal=str(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json'),next_cause_proposal=str(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json'),
    independent_new_phase_review_complete=False,scientific_promotion=False,new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json',c)
prefix=f'''最新实测覆盖：quantile_origin_v24正常完成36inner+32unique blind、0trainingfail，driver44088正常结束不重启。初始与4ownfold实际反馈波均完成，peak10worker；PRE_METRIC_GATE12actualGaussianfullcurve/events/pred/ID/step及六森林/actualT2先于metrictruth。root已读全部36inner指标/完成训练selection曲线摘要及完整outer逐role指标、实际replay，但完整FIT-onlybank/latent/scales独立审计尚在进行，不能称68全独立review完成。此前1011actualuniquejob已review，新增68待审含controls/refits不是68算法。

已启动独立run_quantile_audit_v24.py auditPID{audit['pid']} created{audit['created']}。优先controller snapshot再核对自己的AUDIT_DRIVER身份/log/AUDIT_COMPLETED或AUDIT_FAILED，不重复启动或盲恢复。audit_quantile_v24.py复核全部source/data/model/pred/CURVES/STAGES、saved推理/双metric，并重建完整FIT-only高斯及新normal-exponential链、rankmap/latent/scales/events exact，三decoder同bank。若审计失败修实现/审计协议并排除无效证据，不当模型负结果；冻结model不改。

当前有效初步结果：全部newTime raw/rank/mean/last/Laplacepredictivemedian三fold选0；新rankindependentdualouter对strong[-.5945340809623,-1.01428532178066,-.71771440355454]。v/sigma/topology/function确有运动，无法把全部失败归为inactive。winner对strong0继承旧父，static/learnedterminal相同不宣传policy提升，不推广、不出新ZIP、不扫posteriorlikelihood/tau/treecount/depth/seed/sweeps。

下一SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json仅提案，源码/check/freeze/训练未做。已读primaryTabNetpages3-5/Fig4：sample-conditioned sparsemaxmask从precedingstate产生、reusepriorproduct(gamma-mask)、共享GLU与step专用GLU、sumReludecisionstate，改变端到端表示学习起点而非更多posterior参数。窄四本任务研究目录未找到TabNet同构，不称全历史首次；NODE/featureAttention/PC早已存在。先完成本轮rootfull审计，再审同构并实现uniformmask/learned no-reuse/learned fixedgamma1.5配对controls，raw22 independentdual和合法OOFTimeoffset；FIT-onlyMAE，不读querytruth、不用外部权重。必要sparsemaxKKT/autograd、priorrecursion/mask梯度/同初始化预算、FITnormalization/querygroupinvariance/isolation/save-load检查后独立freeze有限并行。没有下一线模型在训，审计在运行，不因负结果结束整体研究，仍22点验收。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Scope contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8').replace("'AUDIT_COMPLETED.json'}","'AUDIT_COMPLETED.json','SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json'}")
compile(t,str(publisher),'exec');publisher.write_text(t,encoding='utf8')
print(dict(training_done=True,inner=36,blind=32,audit_alive=alive(audit),next_proposal_only=True))
