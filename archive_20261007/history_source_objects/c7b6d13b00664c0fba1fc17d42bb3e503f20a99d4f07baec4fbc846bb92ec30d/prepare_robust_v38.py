"""Prepare an independent robust-estimator phase after mathematical/model gates."""
import sys,shutil,time,unittest
from common import ROOT,read,write,sha
source=ROOT/'robust_adaptation_v38';phase=ROOT/'robust_origin_v38';old=ROOT/'encoder_meta_origin_v37'
if phase.exists():raise FileExistsError('Never replace a research phase')
shutil.copy2(ROOT/'robust_head_primitives_v38.py',source/'robust_primitive.py')
shutil.copy2(old/'snapshot/whole_model.py',source/'whole_model.py')
shutil.copy2(ROOT/'common.py',source/'common.py')
sys.path.insert(0,str(source))
import test_model
t=time.monotonic()
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_model))
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),
            failures=len(r.failures),seconds=time.monotonic()-t,primitive_checks=6)
write(source/'TESTS.json',checks)
if not r.wasSuccessful():raise ValueError('Robust implicit-head engineering tests')
method='''# Converged robust conditional estimation V38

Primary mathematical reference:
https://proceedings.neurips.cc/paper/2019/file/9ce3c52fc54362e22053399d3181c638-Paper.pdf
Differentiable convex layers motivate optimality-condition differentiation.
This implementation is a custom Newton/Armijo solver and first-order IFT,
not that paper's ASA/cone canonicalization or the cvxpylayers package.

Valid negative evidence: V35 conditional L2 deletion, V36 disjoint label roles
and V37 encoder MAML have not produced consistent gains against actual samefold
strong T2/forest ancestors. V37 winner deltas -.062386/0/-.014445 are reused local
diagnostics. No official score is used. Changing seeds/ridge/steps is prohibited.
History includes LP RuleFit, finite IRLS, Laplace NLL and quantile posterior
decoders; those are not this end-to-end implicit conditional estimator. A narrow
source search is not proof of novelty in the complete history or literature.

For learned phi and normalized FIT target r, solve each output jointly over
coefficients: mean(sum(sqrt((phi W-r)^2+.01^2)))+.01/2 ||W||².
All coefficients including intercept are penalized. The Hessian is
phi.T diag(delta²/(e²+delta²)^1.5) phi/n + lambda I, positive definite.
Newton/Armijo stops only when max stationarity <=1e-9. Otherwise fail closed;
do not train with an invalid IFT derivative. The adjoint solves that Hessian,
including both design occurrences in the stationarity derivative. Six primitive
tests include both design/target gradcheck, outlier and mean-loss duplication.
This is smooth regularized absolute estimation, not exact L1 or an unregularized
conditional median. Only first-order IFT is implemented, not MAML second order.

Same random parameter allocation/init and120 whole-FIT updates compare L2,
robust stopped-supervised-feature-gradient, robust implicit gradient, and robust
implicit plus numeric-PC. All retain .01 reconstruction. The stopped control
has no supervised encoder gradient: it is an auxiliary-only representation
control, not equal active capacity. Implicit PC adds two latent energy steps,
not an extra head parameter sweep. AdamW.001, decay.0001, delta/lambda.01 fixed.
Basis is the actual V35 raw-plus-Transformer basis. No outside weights or data.
Time, dual lawful own-FIT row-excluded T2 residual and raw22 independent dual
origins. Time oldIron exact, direct ignores parent NaN slots.

Training fits the conditional head on ALL lawful FIT labels and learns features
from the same FIT MAE; this is not held-role risk or end-to-end label honesty.
V37 was episodic and adapted encoder parameters during conditioning; V38 does
neither. Its new question is the conditional estimating equation and its exact
implicit feature gradient. Units/preprocessing only FIT; query truth physically
absent. Query uses fixed saved encoder/coefficient state, never recalibrates or
adapts from query data/labels. Chunking is computation only.

Own-inner selects completed0/20/40/80/120, residual0=T2. Freeze graph/step before
label-blind outer refit. Fixed mode never touches selection. Six actual V37
episodic Time/direct full trajectories, six historical forests and actualT2
must reproduce before outer truth opens. Finite Bayesian ownfold feedback
orders three unseen PC origins; exhaustion is not learnedstop, equal replay
terminals are not policy benefit. All devfolds reused, related worlds and
uncalibrated noise floor explicit; original689 stays closed. Engineering gates,
nonzero gradients or converged heads are not evidence of score gain.
'''
(source/'METHOD.md').write_text(method,encoding='utf-8')
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','robust_model.py'),
    (source/'robust_primitive.py','robust_primitive.py'),(old/'snapshot/meta_model.py','meta_model.py'),
    (old/'snapshot/encoder_base.py','encoder_base.py'),(old/'snapshot/role_model.py','role_model.py'),
    (old/'snapshot/whole_model.py','whole_model.py'),(old/'snapshot/honest_model.py','honest_model.py'),
    (old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for n in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/n)
(phase/'router.py').write_text("""def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='encoder_meta':
        from meta_model import create as factory
    elif config['method']=='robust_conditional':
        from robust_model import create as factory
    else:raise ValueError('Frozen robust-estimator grammar')
    return factory(config)
""",encoding='utf-8')
w=(old/'worker.py').read_text(encoding='utf-8').replace("('role_adaptation','encoder_meta')",
    "('encoder_meta','robust_conditional')")
(phase/'worker.py').write_text(w,encoding='utf-8')
from model import configs
keep=['T_actual_T2','T_magnitude_time','T_magnitude_dual','G_time_episodic','G_direct_episodic']
g=[dict(c) for c in read(old/'GRAMMAR.json') if c['id'] in keep]+configs()
assert len(g)==17
for c in g:c['line']='robust_conditional'
write(phase/'GRAMMAR.json',g)
initial=[c['id'] for c in g if c['method']!='robust_conditional' or not c['mechanism'].endswith('_pc')]
controller=(old/'controller.py').read_text(encoding='utf-8')
# Only line labels; historical encoder_meta method needs its exact old dispatch.
controller=controller.replace("'encoder_meta'","'robust_conditional'")
controller=controller.replace("('robust_conditional','axial_context','numerical_embedding')",
    "('robust_conditional','encoder_meta','axial_context','numerical_embedding')")
for key,val in [('SOURCES',repr(['common.py','router.py','worker.py','whole_model.py',
    'role_model.py','honest_model.py','encoder_base.py','meta_model.py','robust_model.py','robust_primitive.py'])),
    ('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start)
    controller=controller[:start]+key+'='+val+controller[end:]
start=controller.index('    mechanisms=');end=controller.index('\n',start)
controller=controller[:start]+"    mechanisms=('direct','time','dual','l2','stop_features','implicit','pc')"+controller[end:]
start=controller.index("            for name in (");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(keep[3:]+[c['id'] for c in g if c['method']=='robust_conditional']))+":"+controller[end:]
oldpairs=repr([(n,'role_origin_v36') for n in ('R_time_disjoint_estimate','R_direct_disjoint_estimate')])
assert oldpairs in controller
controller=controller.replace(oldpairs,repr([(n,'encoder_meta_origin_v37') for n in keep[3:]]))
controller=controller.replace('six_actual_V36_full_trajectories_exact=True','six_actual_V37_full_trajectories_exact=True')
controller=controller.replace('actual_encoder_meta_engineering_checks_passed=True','actual_robust_head_engineering_checks_passed=True')
controller=controller.replace('episodic_and_head_and_encoder_adaptation_origins_protected=True',
    'l2_and_robust_stopped_and_implicit_origins_protected=True')
controller=controller.replace("prior=ROOT.parent/'role_origin_v36'","prior=ROOT.parent/'encoder_meta_origin_v37'")
(phase/'controller.py').write_text(controller,encoding='utf-8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'))
write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'TESTS.json',checks)
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
p=read(ROOT/'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json')
p.update(status='implemented_model_checks_passed_pending_actual_FIT_gate',
    source_sha256=sha(source/'model.py'),tests=checks,training_started=False,
    controls=['same-init L2','robust stopped supervised feature gradient (aux only)',
              'robust implicit feature gradient','implicit plus PC'],
    estimator_uses_same_FIT_supervised_risk=True,second_order_MAML_claimed=False)
write(ROOT/'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json',p)
print(dict(phase=str(phase),tests=checks,grammar=len(g),initial=len(initial),training_started=False))
