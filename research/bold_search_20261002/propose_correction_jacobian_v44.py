"""Record a different FIT function-risk hypothesis after actual V43 feedback."""
from datetime import datetime
from common import ROOT, read, write, sha

p = ROOT / 'hidden_edge_origin_v43'
review = read(p / 'ROOT_CURVE_INTERPRETATION.json')
gate = read(ROOT / 'CORRECTION_JACOBIAN_PRIMITIVE_GATE.json')
if review['status'] != 'root_complete_after_independent_audit' or not gate['passed'] or gate['numerical_checks'] != 8:
    raise ValueError('Actual feedback and numerical prerequisites required')
homology = dict(scope='Narrow four permitted task research trees; not whole-history novelty',
    search_terms=['input Jacobian regularization', 'double backpropagation', 'input gradient penalty', 'Sobolev', 'tangent propagation'],
    explicit_function_Jacobian_training_risk_found=False,
    existing=[dict(source='research/evening_dream_20261001/sensitivity_context_v14/sensitivity_context_model.py',
        mechanism='Teacher input-Jacobian geometry for context/retrieval; a derivative feature is not a derivative training-risk penalty'),
        dict(source='research/bold_search_20261002/function_space_v3',
        mechanism='Parameter-Jacobian tangent-function covariance, not a FIT input-sensitivity penalty'),
        dict(source='research/bold_search_20261002/kronecker_gradient_v42/model.py',
        mechanism='Online parameter-gradient metric for hidden matrix updates'),
        dict(source='research/bold_search_20261002/hidden_edge_v43/model.py',
        mechanism='Ordinary original-unit MAE risk for nonlinear hidden edge coefficients'),
        dict(source='research/bold_search_20261002/numerical_embedding_v28/model.py',
        mechanism='Fixed analytical decoder norm bound in PC energy, not learned output-Jacobian risk')],
    distinction='Penalize the continuous-input Jacobian of the learned Time correction, then differentiate that penalty into hidden update parameters. Do not reopen Jacobian retrieval, parameter-NTK, input embeddings or optimizer metrics under a new name.')
write(ROOT / 'CORRECTION_JACOBIAN_HOMOLOGY.json', homology)
proposal = dict(status='numerical_prerequisite_only_complete_expert_model_not_implemented',
    parent_review=str(p / 'ROOT_CURVE_INTERPRETATION.json'), parent_review_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json'),
    mechanism='FIT-only continuous-input Jacobian risk of the learned correction, with double backward into actual ownFIT hidden updates',
    observations=[
        'All V43 nonzero frozen outer functions lose to actual strong parents, including the smaller shared-input class. Projection, original preservation, actual coefficient gradients and function changes are valid.',
        'FIT increases do not transfer; ordinary affine/edge risk has not established a gain. Change function-risk supervision rather than spline knots/degree/width or optimizer seed/epoch.',
        'Derivative sensitivity has not yet been measured; it is only a different plausible hypothesis, not a proved failure cause or guarantee of gain.'],
    primary_sources=[dict(url='https://arxiv.org/html/1908.02729', section='2.1-2.3 equations2-6',
        used='Joint supervised objective plus squared input-output Jacobian norm and differentiation of its computational graph'),
        dict(url='https://raw.githubusercontent.com/facebookresearch/jacobian_regularizer/main/jacobian/jacobian.py', lines='31-54,67-78',
        used='Autograd with create_graph and retain_graph for the Jacobian penalty; scalar output needs no random projection')],
    homology=homology,
    formula=dict(continuous_coordinates='21 official continuous fields, globally scaled using current ownFIT features only; spout_no remains a fixed discrete category',
        correction='dTime=.25*d6-.25*d0+.5*mean(d0..d5), where dj=learnedExpert_j-frozenReference_j',
        unit='Current ownFIT mean trueTime, frozen; no query target or official score unit',
        loss='mean(abs(parentTime+dTime-trueTime))/unit + .5*lambda*mean(sum_i (partial(dTime/unit)/partial(z_i))^2)',
        coefficient='lambda=1 fixed, no coefficient search',
        gradient='autograd.grad(sum(dTime/unit), z, create_graph=True); loss backward into only allowed update parameters',
        reference='Frozen reference parameters stay frozen, but reference input derivatives must remain in the graph. WarmT2._delta currently no_grads reference, so it cannot be reused for this penalty without an explicitly tested input-differentiable path.',
        encoding='Current expert.encode detaches through NumPy. Differentiable FIT raw-to-expert coordinates must be explicitly implemented and value/gradient audited; no silent detached penalty.',
        row_independence='Scalar predictions are row-separable. No cross-row context, querybatch statistics or category derivative in this risk.',
        rounding='Only smooth Time correction is penalized. Full inference retains exact restored Product round10 and oldIron; do not claim differentiation of rounding or unavailable full parent teacher function.'),
    required_controls=['Actual V41 affine full-delta and V43 cubic/shared ordinary full trajectories, all same legal ownFIT starts',
        'Same initialization/parameter class/FIT exposure ordinary MAE versus correction-Jacobian risk for affine, independent cubic and shared cubic branches',
        'lambda0 function/objective/gradient identity with actual historical ordinary trajectory; fixed lambda1 risk is the intervention, not a hyperparameter sweep',
        'Actual historical T2/forest strong local parents, full base/reference/map preservation and oldIron exact'],
    author_adaptations=['Apply derivative risk to the learned regression correction instead of classification logits.',
        'FIT-standardized numerical coordinates and original-unit target scale; exclude actual categorical spout.',
        'Scalar output uses an exact row-separable input derivative, without multi-class random projections.',
        'Frozen locally trained lawful T2 starts and AdamW, not the author experimental architecture/data/weights. No classification-margin theorem is claimed here.'],
    fixed_budget='16 original-unit FIT MAE epochs with existing AdamW eta.0003/decay.003/batch256; same seeded FIT exposure. Fixed lambda1 and no spline/grid/risk-strength/seed/epoch sweep.',
    required_next=['Review legal capsule/source/coordinate schemas and primary mathematics before implementation',
        'Complete differentiable raw encoding and learned-minus-frozen correction; original parameters frozen but reference input gradient present',
        'Actual FIT gradient finite-difference and second-gradient checks, frozen-map/source identity and real penalty/parameter/function movement',
        'Historical ordinary full trajectory/prediction/ID/epoch controls exact; category fixed, no query differentiation or query target access',
        'Fixed ignores selection, save/load and grouped inference; necessary full model/actual FIT checks then independent freeze finite dynamic workers',
        'Owninner only chooses completed0/2/4/8/12/16, then fixed graph/config/epoch blindouter and PRE_METRIC_GATE before truth'],
    prospective_full_trajectory_audit='Nine new inner risk trajectories, three parameter classes times three folds, declared before training or new outer results',
    data_boundary='Official train only. Neural ownFIT warm parent is in-sample, not OOF; query actualIDs physically absent from capsules and all FIT optimizers. Forest remains actual row-excluded OOF. No externalweights/data, original689 or official score reward.',
    limitations=['Derivative risk may suppress useful nonlinear corrections and hurt average WMAPE.',
        'A local FIT Jacobian constraint is not a global Lipschitz bound, physical conservation rule or proof of generalization.',
        'The penalized smooth correction omits rounded deployment effects; report this adaptation, not the exact full-predictor derivative.',
        'Related reused development worlds and uncalibrated noise floor remain; equal replay terminal values mean no policy uplift.',
        'Eight primitive checks are not a complete model, training, competitive gain, TabPFN or full DreamRSI/RRSI.'],
    primitive_gate=gate, full_model_implemented=False, independently_frozen=False,
    actual_FIT_training_started=False, scientific_promotion=False, new_submission_created=False)
write(ROOT / 'CORRECTION_JACOBIAN_RISK_PROPOSAL.json', proposal)
current = read(ROOT / 'CURRENT_PHASE.json')
current.update(latest_proposal='CORRECTION_JACOBIAN_RISK_PROPOSAL.json',
    next_mechanism_status='Eight numerical-only checks passed; complete expert model/actual checks/freeze/training not implemented',
    checked_at=datetime.now().astimezone().isoformat())
write(ROOT / 'CURRENT_PHASE.json', current)
prefix = (
    '最新root闭环：hidden_edge_origin_v43正常完成30inner+26unique blind、0fail，driver38180 created1790943019.5731983正常结束不重启。'
    '独立audit42740 created1790943360.5356438已在main工作前记录真实identity/source，正常完成56artifact/hash/保存推理/双metric、'
    '全部selected FIT坐标及参数冻结检查、训练前固定9new inner完整FIT轨迹/CURVES/STAGES/tensors/maps/pred exact；不是所有NN重建。'
    'root亲读全部30inner指标、9new六checkpoint曲线与首末梯度、全部30outer角色双metric/实际父子/replay，'
    'ROOT_CURVE_INTERPRETATION/reviewed_jobs/registry完成，总2545actualuniquejob含controls/refits不是2545算法。'
    '六actualV41 affine全轨迹、十八V12普通inner/outer全CURVES及森林/T2盲PRE_METRIC_GATE先truth。\n\n'
    'V43 piecewise选8/2/0，cubic8/12/0，shared16/16/0；strong变化piecewise[-.006561493153,-.014370771721,0]、'
    'cubic[-.012357486877,-.029481118874,0]、shared[-.004718245521,-.011727737679,0]。'
    'dev1cubic inner+.00085829未转移；winnerstrongmean-.009827039625，dev0/dev2继承旧父，不推广不出ZIP。'
    '真实非线性函数/系数/梯度运动且投影有效、original/reference冻结，非inactive/solver错误。shared10192参数与edge163072容量不同，'
    '不同epoch/grids不能冒纯smoothness/capacity因果。static/learned10arm三terminal相同，无policy增益。禁止knots/degree/width/lr/seed/epoch扫参挽救。\n\n'
    '最新CORRECTION_JACOBIAN_RISK_PROPOSAL仅不同函数风险提案，correction_jacobian_primitives_v44八数值checks通过，'
    '未读officialFIT，完整model/actualchecks/freeze/train全部未做，当前无NN在训。PrimaryJacobian regularization2.1-2.3eq2-6与作者'
    'jacobian.py31-54/67-78已读；旧inputJacobian检索/parameterNTK/optimizer metric已有，不能换名冒新。'
    '下一短检查在21点前落实有依据有限风险：FIT21continuous scaled坐标，learned-minus-frozen Time correction输入Jacobian平方风险，'
    'lambda1固定；actualV41 affine/V43 cubic/shared ordinary同起点预算controls必需。原reference参数冻结但输入导数必须保留，'
    '旧WarmT2._delta no_grad和encode NumPy detach不能直接冒正确导数。spout保持category，不对round10求导，完整七专家原公式/oldIron保留。'
    '先数学/实际gradient与隔离/保存加载/旧完整轨迹检查，再独立freeze动态并行。八primitive不是NN或泛化证据。'
    '20:30冻结导出优先、21:00不新探索、22点验收不变；没有合格新ZIP如实说明，不凑5个，不恢复正常结束进程。\n\n')
old = (ROOT / 'SUPERVISOR.txt').read_text(encoding='utf8')
marker = '监督本对话 D:\\AI+钢铁 的10月2日研究'
index = old.rfind(marker)
if index < 0:
    raise ValueError('Stable supervision rules absent')
text = prefix + old[index:]
(ROOT / 'SUPERVISOR.txt').write_text(text, encoding='utf8')
automation = read(ROOT / 'AUTOMATION_UPDATE.json')
automation['prompt'] = text
write(ROOT / 'AUTOMATION_UPDATE.json', automation)
publisher = ROOT / 'publish.py'
t = publisher.read_text(encoding='utf8')
t = t.replace("'kronecker_gradient_v42')", "'kronecker_gradient_v42','hidden_edge_v43')")
t = t.replace("'kronecker_origin_v42'):", "'kronecker_origin_v42','hidden_edge_origin_v43'):")
if "'CORRECTION_JACOBIAN_RISK_PROPOSAL.json'" not in t:
    t = t.replace('AGG.update({', "AGG.update({'CORRECTION_JACOBIAN_RISK_PROPOSAL.json','CORRECTION_JACOBIAN_HOMOLOGY.json','CORRECTION_JACOBIAN_PRIMITIVE_GATE.json',", 1)
publisher.write_text(t, encoding='utf8')
compile(t, str(publisher), 'exec')
print(dict(root_reviewed_unique_jobs=2545, next_numerical_checks=8, next_model_training=False))
