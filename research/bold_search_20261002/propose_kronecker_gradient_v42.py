"""Record the closed V41 negative evidence and a different finite optimizer geometry."""
from datetime import datetime
from common import ROOT,read,write,sha
p=ROOT/'factor_origin_v41';review=read(p/'ROOT_CURVE_INTERPRETATION.json')
if review['status']!='root_complete_after_independent_audit':raise ValueError('Parent not reviewed')
primitives=read(ROOT/'KRONECKER_GRADIENT_PRIMITIVE_GATE.json')
if not primitives['passed'] or primitives['numerical_checks']!=8:raise ValueError('Numerical prerequisite incomplete')
homology=dict(scope='Narrow four permitted task research trees; no claim of entire historical novelty',
    explicit_Shampoo_matrix_AdaGrad_grafting_source_found=False,
    existing_distribution_Fisher_natural_gradient=True,existing_empirical_tangent_function_kernel=True,
    existing_auxiliary_Iron_gradient_conflict_projection=True,existing_low_rank_hidden_factors=True,
    rejected_reopening=['afternoon joint_gradient_v7 already implements auxiliary gradient projection; do not rename it PCGrad',
        'function_space_v3 already includes parameter-Jacobian tangent features; do not rename a kernel head as new NTK',
        'overnight_20260930 includes teacher-anchor/distillation risk; do not rename an output penalty as new distillation'],
    actual_old_auxiliary_source='research/afternoon_dream_20261001/joint_gradient_v7/joint_model.py',
    proposed_difference='Online left/right full gradient second moments change update directions for the same unrestricted existing hidden matrices; neither a rank sweep nor a gradient projection/conditional-head/density model')
write(ROOT/'KRONECKER_GRADIENT_HOMOLOGY.json',homology)
proposal=dict(status='numerical_prerequisite_only_complete_model_not_implemented',
    parent_review=str(p/'ROOT_CURVE_INTERPRETATION.json'),parent_review_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'),
    mechanism='Per-field matrix second-moment preconditioning of unrestricted own-FIT hidden deltas, with diagonal AdaGrad and norm-grafted matrix controls',
    observations=[
        'V41 unrestricted hidden-only and rank2 updates are all active and valid, yet all nonzero blind strong-parent deltas are negative.',
        'Hidden-only updates improve weaker ordinary full continuation, so update restrictions alone do not demonstrate strong-parent improvement. Learned and fixed factors are close.',
        'Change the gradient metric for the same full hidden update class instead of increasing factor rank or extending its failed epochs. A benefit from correlated matrix directions is a hypothesis, not a diagnosis already proved.'],
    primary_sources=[
        dict(url='https://proceedings.mlr.press/v80/gupta18a/gupta18a.pdf',section='1.1 Algorithm1 and Lemma4',
            used='L+=GG^T;R+=G^TG;left/right inverse fourth roots; row-major Kronecker direction'),
        dict(url='https://raw.githubusercontent.com/google-research/google-research/master/scalable_shampoo/pytorch/shampoo.py',
            lines='26-30,95-108,221-248,319-336',used='Online statistics and explicit AdaGrad norm grafting',
            implementation='Independently implement CPU spectral roots per field; no author model, training data or weights downloaded')],
    homology=homology,
    formula=dict(matrix='Each original hidden matrix is [input,output], grouped separately by actual field identity',
        statistics='L_t=1e-12 I+sum(G_s G_s^T); R_t=1e-12 I+sum(G_s^T G_s); D_t=sum(G_s^2)',
        diagonal_control='A_t=G_t/(sqrt(D_t)+1e-8)',
        matrix_direction='P_t=L_t^(-1/4) G_t R_t^(-1/4)',
        grafted_direction='P_t * ||A_t||_F / ||P_t||_F per field; zero gradient gives zero direction',
        update='Unrestricted hidden delta -= fixed eta direction; same loss, FIT batches and original frozen tensors',
        reference='All original input/bias/coordinate/head/log_center/normalization and seven references remain fixed; complete restored Time formula and old Iron preserved'),
    required_controls=['actual V41 full_hidden_delta AdamW trajectories exact',
        'same parameter class diagonal AdaGrad, matrix direction and norm-grafted matrix direction',
        'actual same-fold T2/historical row-excluded forest strongest controls',
        'norm grafting separates a direction change from only changing layerwise step magnitude'],
    fixed_budget='16 original-unit MAE epochs; eta0.0003 fixed, batch256/permutation/exposure equal; no damping/eta/epoch/seed sweep',
    optimizer_adaptation='Separate 2D field blocks instead of one 3D tensor, float64 statistics/eigensolves, no momentum, no preconditioner EMA, no additional weight decay; not the full distributed author implementation',
    required_next=['Recheck complete own-FIT model and new optimizer integration before actual training',
        'Matching initialization and exposure; actual within-matrix off-diagonal state/direction/function movement',
        'All frozen originals/references/normalization unchanged and old Iron exact',
        'Positive spectral root residual and fail-closed nonfinite states; no silent optimizer fallback',
        'Fixed ignores selection; query never updates metric statistics; save/load selected parameters and online state',
        'Actual V41 AdamW historical predictions/ID/epoch/fullCURVES exact before outer metrics',
        'Own-inner completed0/2/4/8/12/16 freezes graph/config/epoch, then blind outer and independent artifact audit'],
    data_boundary='Same-FIT locally self-trained checkpoints only. Neural FIT parent in-sample, not OOF. Real outer/query labels physically absent; official/689 not reward. No external data/weights/online inference.',
    limitations=['Changing optimizer geometry is not proof of a Hessian/Fisher estimate, noise floor or better generalization.',
        'Paper convex regret guarantees do not apply to these finite nonconvex expert updates.',
        'Development folds are reused; related finite replay views remain limitations; equal terminals imply no policy uplift.',
        'No full TabPFN or full DreamRSI/RRSI claim; complete original T2 deployed formula still required.'],
    numeric_prerequisite=primitives,full_model_implemented=False,actual_FIT_training_started=False,
    independently_frozen=False,scientific_promotion=False,new_submission_created=False,
    prospective_full_trajectory_audit='Fix all three new optimizer mechanisms times three inner folds before new metrics',
    primitive_pretest_repair='Initial numerical root check used float32 eye against float64 roots; corrected test dtype before any official FIT/model/freeze; no training evidence invalidated')
write(ROOT/'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json',proposal)
current=read(ROOT/'CURRENT_PHASE.json')
current.update(latest_proposal='KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json',
    next_mechanism_status='Eight numerical-only checks passed; complete model/actual checks/freeze/training not implemented',
    next_numeric_source_sha256=primitives['source_sha256'],checked_at=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',current)
prefix=('最新root闭环：factor_origin_v41正常完成27inner+23unique blind、0fail，driver22104正常结束不重启。'
    '独立audit19208 created1790940084.1245465已在自己main工作前记录真实identity/source，正常完成50artifact/hash/保存推理/双metric、'
    '所有selected factor/base/reference exact及训练前固定9inner完整FIT曲线/events/tensors/pred exact；不是所有NN重建。'
    'root亲读全部27inner指标、9new完整checkpoint曲线和27outer role双metric/实际strong父子/replay，'
    'ROOT_CURVE_INTERPRETATION/reviewed_jobs/registry完成，总2433actualuniquejob含controls/refits不是2433算法。'
    '18actualV12普通inner/outer fullCURVES及森林/T2盲PRE_METRIC_GATE先truth。\n\n'
    'V41 fullhidden strong变化[-.0005029456594,-.0065678671001,0]；fixedfactor[-.0012137141666,-.0042633933405,0]；'
    'learnedfactor[-.0012036350325,-.0042229487650,0]。三foldwinnerstrong0均继承旧父，不推广不出ZIP。'
    '所有dev2选0；fullhidden dev0/dev1选8/16，factors选2/12。真实matrix/gradient/A/B/function运动，'
    'full最大rank16、factor rank2，原input/bias/head/W0/reference/statistics exact冻结；不是inactive或solver错。'
    '新update虽胜弱ordinary continuation，仍不胜strong父；static/learned9arm三个terminal相同，无policy收益。'
    '禁止rank/alpha/lr/seed/epoch扫参挽救。\n\n'
    '最新KRONECKER_GRADIENT_ORIGIN_PROPOSAL为不同梯度几何提案：kronecker_gradient_primitives_v42八数值checks通过，'
    '没读官方FIT、完整model/actualchecks/freeze/训练未做，当前无NN在训。Primary Shampoo1.1 Algorithm1及Google Research'
    'scalable_shampoo作者add_statistics/precondition/graft源码已读。四本task目录窄查未找到Shampoo，不冒全历史首次；'
    'PCGrad相似Iron投影/NTK tangent/teacher anchor历史已找到并拒绝换名重开，见KRONECKER_GRADIENT_HOMOLOGY。'
    '下一短检查落实same-FIT unrestricted fullhidden更新的在线L+=GG.T/R+=G.TG inversefourthroot，'
    'diagonal AdaGrad/matrix/按同field diagonalnorm graft配对；actualV41 fullDelta AdamW完整历史必需。'
    '分field2D、float64 eigensolve、无momentum/EMA/额外decay是显式adaptation，不是exactHessian/Fisher/凸定理适用。'
    'eta.0003/eps固定不扫，16epochs/owninner0/2/4/8/12/16完成点freeze再blind；只读FIT梯度，'
    'query不更新preconditioner，reference/完整Productround10/MDV2/oldIron保留。'
    '先实际方向运动/隔离/save-load/旧历史等必要checks，再独立freeze动态并行。'
    '初primitive检查dtype错误已在任何officialFIT/freeze前修复，仅工程test，未影响已完成V41。'
    '正常finite完成不是daemon故障，不恢复旧driver/audit，整体任务仍继续22点验收，下一短检查实现新机制。\n\n')
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');marker='监督本对话 D:\\AI+钢铁 的10月2日研究';i=old.rfind(marker)
if i<0:raise ValueError('Stable supervision rules absent')
text=prefix+old[i:];(ROOT/'SUPERVISOR.txt').write_text(text,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=text;write(ROOT/'AUTOMATION_UPDATE.json',a)
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8')
if "'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json'" not in t:
    t=t.replace("AGG.update({", "AGG.update({'KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json','KRONECKER_GRADIENT_PRIMITIVE_GATE.json','KRONECKER_GRADIENT_HOMOLOGY.json',",1)
publisher.write_text(t,encoding='utf8');compile(t,str(publisher),'exec')
print(dict(parent_root_reviewed=50,total_root_jobs=2433,next_numeric_checks=8,next_model_in_training=False))
