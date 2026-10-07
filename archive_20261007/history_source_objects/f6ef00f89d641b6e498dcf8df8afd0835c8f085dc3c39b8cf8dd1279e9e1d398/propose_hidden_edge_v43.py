"""Record a different internal function class after the V42 negative evidence."""
from datetime import datetime
from common import ROOT, read, write, sha

p = ROOT / 'kronecker_origin_v42'
review = read(p / 'ROOT_CURVE_INTERPRETATION.json')
gate = read(ROOT / 'HIDDEN_EDGE_PRIMITIVE_GATE.json')
if review['status'] != 'root_complete_after_independent_audit' or not gate['passed'] or gate['numerical_checks'] != 12:
    raise ValueError('Prerequisites incomplete')
homology = dict(scope='Narrow four permitted task research trees; not a whole-history novelty claim',
    explicit_hidden_edge_KAN_source_found=False,
    existing=[dict(source='research/overnight_20260930/input_views.py:TaskSplineView',
        mechanism='FIT raw-field cubic spline and pair tensor blocks feeding downstream neural encoders'),
        dict(source='research/bold_search_20261002/tabm_model.py:FitRepresentation',
        mechanism='Raw numerical piecewise coordinates feeding a shared ensemble'),
        dict(source='research/bold_search_20261002/oblique_pursuit_v10/model.py',
        mechanism='Loss-driven oblique scalar ridge functions and global coefficient refit'),
        dict(source='research/bold_search_20261002/factor_adaptation_v41/model.py',
        mechanism='Affine hidden edge matrix updates at an actual own-FIT T2 start')],
    distinction='Insert learned univariate nonlinear edge residuals into the existing hidden affine map of the lawful own-FIT seven experts. The original input embedding and GELU remain. This differs in both coordinate location and inherited function from raw-field spline input models; it is not a claim that all splines are new.',
    rejected='Do not reopen raw-field PLE/spline embedding, change its knots under a KAN name, or advertise this residual adaptation as the complete author KAN.')
write(ROOT / 'HIDDEN_EDGE_HOMOLOGY.json', homology)
proposal = dict(status='numerical_prerequisite_only_complete_expert_model_not_implemented',
    parent_review=str(p / 'ROOT_CURVE_INTERPRETATION.json'), parent_review_sha256=sha(p / 'ROOT_CURVE_INTERPRETATION.json'),
    mechanism='Function-preserving, FIT-projected nonlinear hidden edge residuals at the actual same-FIT T2 expert start',
    observations=[
        'V42 has real online moment/direction/function movement with valid roots, yet all new frozen strong-parent differences remain negative or initial-parent zero.',
        'Changing matrix gradient geometry did not establish strong-parent gain. Change the internal affine edge function class, not matrix epsilon, momentum, eta or epochs.',
        'Internal nonlinear edge functions may expose corrections unavailable to a plain affine hidden delta. This is unproved; their larger class can overfit more.'],
    primary_sources=[dict(url='https://arxiv.org/html/2404.19756v5', section='2.2 equations2.2-2.12',
        used='Learnable univariate edge functions, sum across incoming edges and spline coefficient parameterization'),
        dict(url='https://raw.githubusercontent.com/KindXiaoming/pykan/master/kan/KANLayer.py', lines='116-158',
        used='Separate base and spline edge responses before summing incoming edges'),
        dict(url='https://raw.githubusercontent.com/KindXiaoming/pykan/master/kan/spline.py', lines='2-44,45-72',
        used='Cox-de Boor basis recurrence and edge coefficient contraction; independent clamped implementation')],
    homology=homology,
    formula=dict(hidden='Frozen original input embedding and GELU give h[row,field,input] for each lawful expert',
        map='Min/max and span of h use only current own-FIT features and frozen expert; all stored and immutable at query',
        bases='Seven basis coordinates per hidden input: degree1 with six intervals or degree3 with four intervals; fixed open-clamped uniform knots',
        projection='On FIT only, regress each finite B-spline coordinate on [1,u] with a float64 pseudoinverse. At every row subtract that same frozen projection.',
        residual='d_j(h)=sum_i,k C[field,i,j,k] * (B_k(u_i)-[1,u_i] A_i,k)',
        preactivation='Original h W0+b plus d(h), then original GELU; all C start exactly zero',
        tails='Raw B basis uses constant clamped tails. Projected basis has an explicit affine tail from the frozen [1,u] subtraction; do not claim bounded nonlinear residual tails.',
        constant='Constant FIT hidden coordinates have rank-deficient [1,u]; pseudoinverse handles them, FIT nonlinear residual is zero',
        claim_scope='Orthogonal only to declared FIT constant/linear span, not to all additive functions or a global KAN theorem'),
    required_controls=['Actual V41 unrestricted affine hidden delta AdamW full trajectories and actual T2/forest strong local parents',
        'Same initial function: affine-only delta versus degree1 and degree3 nonlinear edge residuals',
        'Degree1/degree3 both have seven coefficient coordinates per edge. Grids differ; do not claim a pure smoothness-only intervention.',
        'Keep affine old tensors frozen for pure nonlinear branches, so a tiny affine re-optimization cannot masquerade as learned nonlinear edge evidence'],
    fixed_budget='16 original-unit FIT MAE epochs, AdamW eta .0003 and decay .003; batch256 and same seeded FIT exposure. No knot/degree/width/lr/seed/epoch sweep.',
    author_adaptations=['Retain old GELU and affine path instead of replacing them by author KAN summation-only nodes.',
        'Zero residual coefficients preserve the already trained legal start, rather than author random initialization.',
        'Freeze FIT latent map/grid/projection; no adaptive author grid update.',
        'No author pruning, symbolic fit, external weights/data or pretrained model. This is a KAN-inspired residual edge function, not the complete method.'],
    required_next=['Review actual capsule/hidden activation identities and shapes without publishing any trained coefficients or coordinate arrays',
        'Complete model with both nonlinear branches and affine historical control; exact initial restored seven-network Time formula/old Iron',
        'Actual coefficient gradients, nonlinear function motion, FIT finite-span orthogonality and projection immutability',
        'No gradient into original input/coordinate/bias/head/normalization/reference; query cannot update maps',
        'Fixed ignores selection; FIT/query true IDs remain physically separated; save/load and query grouping',
        'Actual ordinary/affine control full curves/epochs/predictions/IDs exact before blind metric truth',
        'Necessary engineering and actual FIT checks, then independent freeze and finite dynamic multiworker execution',
        'Own-inner chooses only completed0/2/4/8/12/16, freezes before label-blind outer; no outer graph/mix/reward tuning'],
    prospective_full_trajectory_audit='Specify all six new nonlinear inner trajectories (two mechanisms times three folds) before new training/outer results',
    data_boundary='Only official train and lawful own-FIT locally trained capsules. Neural FIT base is in-sample, not OOF. Query/outer targets absent from worker/model/optimizer. Original689 and official scores excluded from exploration reward.',
    limitations=['Larger nonlinear class can overfit; numerical partition/gradient/projection checks do not prove competitive gain.',
        'FIT min/max may compress a latent coordinate and has limited tail support; log these actual exposures rather than assume they explain old failures.',
        'Related reused development folds and uncalibrated noise floor remain; equal replay terminals give no policy improvement.',
        'No complete TabPFN or complete DreamRSI/RRSI claim, and no newly established official96.53.'],
    primitive_gate=gate, full_model_implemented=False, independently_frozen=False,
    actual_FIT_training_started=False, scientific_promotion=False, new_submission_created=False,
    primitive_pretest_repair='Initial centered edge gradcheck sampled an exact FIT clamp endpoint. Retested at a declared interior point; zero repeated-knot denominators also made explicitly safe before any official FIT/model/freeze. Endpoint/tail behavior is tested separately, not claimed differentiable at clamp corners.')
write(ROOT / 'HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json', proposal)
current = read(ROOT / 'CURRENT_PHASE.json')
current.update(latest_proposal='HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json',
    next_mechanism_status='12 numerical-only checks passed; complete expert model/actual FIT checks/freeze/training not done',
    checked_at=datetime.now().astimezone().isoformat())
write(ROOT / 'CURRENT_PHASE.json', current)
prefix = (
    '最新root闭环：kronecker_origin_v42正常完成30inner+26unique blind、0fail，driver16028正常结束不重启。'
    '独立audit23616 created1790941530.8709855已在main工作前记录真实identity/source，正常完成56artifact/hash/保存推理/'
    '双metric/selected参数与在线moments状态检查，训练前固定9new inner全轨迹/CURVES/STAGES/网络与metric状态/pred exact；不是所有NN重建。'
    'root亲读全部30inner、9new六checkpoint完整曲线与首末gradient统计、30outer role双metric/实际strong父子/replay，'
    'ROOT_CURVE_INTERPRETATION/reviewed_jobs/registry完成，总2489actualuniquejob含controls/refits不是2489算法。'
    '六actualV41 fullDelta及十八actualV12普通inner/outer fullCURVES、森林/T2盲PRE_METRIC_GATE先truth。\n\n'
    'V42 diagonal/grafted选0/4/0，matrix选0/16/0；strong变化diagonal[-.00226965581376,-.00415819038147,0]，'
    'matrix[-.00226965581376,-.00299904526985,0]，grafted[-.00226965581376,-.00442864105031,0]。'
    'winner三fold0均继承强历史父，不推广不出ZIP。dev1grafted对diagonal同epoch4 inner+.00011989但outer-.00027045；'
    'matrix不同epoch/stepnorm不能冒纯方向收益。实际offdiag moments/gradient方向/函数均运动，root残差<=约3.44e-8、'
    'graftnorm误差约1e-8，query不改metric/original/reference；非inactive/solver错误，也不是Hessian/Fisher/noise-floor证明。'
    'static/learned10arm三terminal相同，无policy增益，禁止epsilon/lr/momentum/seed/epoch扫参挽救。\n\n'
    '最新HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL仅完整新结构提案，hidden_edge_primitives_v43十二数值checks通过，'
    '没有读official FIT、完整专家model/实际检查/freeze/训练未实现，当前无NN在训。PrimaryKAN2.2eq2.2-2.12及'
    '作者KANLayer/spline forward已读；旧raw-field spline/PLE/oblique spline和hidden affine均存在，不冒全历史首次。'
    '下一短检查落实actual same-FIT七专家既有hidden affine位置的可学非线性edge residual：FIT latent min/max，'
    'degree1六interval/degree3四interval各7basis，FIT-only减去[1,u]投影，zero coefficients保持原函数，'
    '保原GELU/W0与完整Productround10/MDV2/oldIron。不是完整KAN、不是输入spline换名；固定grid不扫。'
    '先真实hidden/capsule/FIT-query隔离、梯度/非线性实际运动/正交范围/保存加载和actualV41完整轨迹等必要检查，'
    '独立freeze后有限动态并行。原basis tails clamp，投影后affine tails须明示；只声称声明有限FIT线性空间正交。'
    '数值初检clamp端点中心差分不适用已修正测试，未读官方数据，不当效能负证据。'
    '20:30冻结导出优先、21:00不新探索、22点验收不变；无合格新ZIP直说，正常有限driver/audit不恢复。\n\n')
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
if "'HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json'" not in t:
    t = t.replace('AGG.update({', "AGG.update({'HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json','HIDDEN_EDGE_HOMOLOGY.json','HIDDEN_EDGE_PRIMITIVE_GATE.json',", 1)
publisher.write_text(t, encoding='utf8')
compile(t, str(publisher), 'exec')
print(dict(root_reviewed_unique_jobs=2489, next_numerical_checks=12, next_model_in_training=False))
