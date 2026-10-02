"""Separate source/estimator failure motivates episodic adaptation of the encoder itself."""
import sys,shutil,time,unittest
from common import ROOT,read,write,sha
source=ROOT/'encoder_meta_v37';phase=ROOT/'encoder_meta_origin_v37';old=ROOT/'role_origin_v36'
if phase.exists():raise FileExistsError('Never replace a research phase')
sys.path.insert(0,str(source))
import test_model
t=time.monotonic()
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_model))
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),seconds=time.monotonic()-t)
write(source/'TESTS.json',checks)
if not r.wasSuccessful():raise ValueError('Meta-encoder tests')
method='''# Encoder-conditioned FIT episodes V37

Primary MAML source: https://proceedings.mlr.press/v70/finn17a/finn17a.pdf
Algorithm1 and equations1-3 motivate a support gradient step followed by the
gradient of a held-role loss through that step. This is supervised regression,
not RL. Only this competition's lawful training FIT is used; no outside tasks,
data, pretrained weights, foundation priors or synthetic prior pretraining.
Repeated episodes of one table are NOT diverse independent meta-learning tasks.

Actual V35 conditional-head deletion did not remove target memorization from
the learned encoder. V36 label-role separation reduced late independent-direct
overfit but completed inner remains only about93.0-93.2; residual early gains
failed frozen outer (-.018567/0/-.067985 for the finite winner versus strong).
These are valid negative evidence, not proposed or official scores.
Do not rescue either recipe by more steps/seeds/ridge/width.

History already contains evening support_adaptation_v17: three gradient steps
in a query-local nonlinear tanh HEAD, meta-gradient into fixed encoder/initializer.
It also contains local/global differentiable posterior heads and V35 head deletion.
The new adaptation changes the ENCODER parameter tensor using support-target risk,
then solves the support head again in that changed feature space. The global
initialization is optimized with a second derivative through that encoder update.
This is a limited new risk mechanism, not a first generic MAML/TabPFN/Dream-RSI.

Actual FIT IDs define a seeded label-blind, varying support<=256 and meta-query<=128
partition; no invented time or ID features. Four paired mechanisms:
episodic ridge with fixed encoder during conditioning; support-gradient head only;
support-gradient encoder + head re-solve; numeric-PC encoder version.
All have same allocation/init, own-ID episode schedule and120 whole episode updates,
same AdamW.001/decay.0001, ridge.01, innerstep.05, clipped inner norm2.
No hyperparameter sweep. Same architecture32D/2blocks is retained; explicit
attention math (need_weights=True) enables second backward, never edits old controls.
Both Time/dual lawful own-FIT OOF residual and raw22 independent-dual branches.

For support S, theta'=theta-.05 clipped-gradient of support MAE+.01 reconstruction;
target units come ONLY from S. Recompute ridge head from S in theta', score
meta-query Q targets at theta' and update theta through that loss (second order).
Episodic baseline keeps theta, head-only moves the regression coefficients instead.
Normalization uses only full FIT features, not query features/labels. Optimizer
does intentionally see every FIT role's meta-query labels across episodes: not
end-to-end label honesty. T2 upstream was trained on legal full FIT, also not
episode-wise target-independent. Real inner/outer query is excluded from all FIT,
memory and upstream teachers and NEVER enters support adaptation.

At checkpoint, condition once on ALL lawful FIT support and cache changed encoder
tensors/head; no global initialization change during inference. Support count
256 in meta-training versus full FIT at inference is an explicit scale mismatch.
Own-inner chooses completed0/20/40/80/120; residual0 exactlyT2, direct0 conditioned
initial network. Graph/step freeze precedes blind outer. Fixed path never reads
selection. Time oldIron exact. Direct raw22 ignores NaN parent slots.
Float32 query-group shape can cause small GEMM drift (test1e-7 relative/1e-5 absolute);
same-batch serialized inference must remain exact. Gradient motion/energy are
diagnostics, not proof of gain/noise floor. Related dev folds reused;689 closed.

Six actual V36 Time/direct full trajectories, six forests and actualT2 control
gates precede outertruth. Local Bayesian real ownfold feedback orders three PC
origins; finite grammar exhaustion is not learnedstop, equal replay terminals
are not policy gain. Cannot claim official96.53 or a submission before full export.
'''
(source/'METHOD.md').write_text(method,encoding='utf-8')
write(ROOT/'ENCODER_META_ORIGIN_PROPOSAL.json',dict(status='implemented_tested_pending_actual_FIT_gate',
    source_sha256=sha(source/'model.py'),tests=checks,
    valid_negative_source=str(old/'OUTER_REVIEW.json'),
    prior_homology='evening support_adaptation_v17 adapts nonlinear head, not encoder parameters',
    primary='https://proceedings.mlr.press/v70/finn17a/finn17a.pdf',
    new_mechanism='support-gradient encoder adaptation, support head re-solve and second-order metaquery risk',
    scale_mismatch='episode support<=256 versus deployment whole FIT',
    independent_tasks_claimed=False,end_to_end_honesty_claimed=False,
    training_started=False,scientific_promotion=False))
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','meta_model.py'),
    (source/'encoder_base.py','encoder_base.py'),(old/'snapshot/role_model.py','role_model.py'),
    (old/'snapshot/whole_model.py','whole_model.py'),(old/'snapshot/honest_model.py','honest_model.py'),
    (old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for n in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/n)
(phase/'router.py').write_text("""def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='role_adaptation':
        from role_model import create as factory
    elif config['method']=='encoder_meta':
        from meta_model import create as factory
    else:raise ValueError('Frozen meta-encoder grammar')
    return factory(config)
""",encoding='utf-8')
w=(old/'worker.py').read_text(encoding='utf-8').replace("('role_adaptation','whole_support')",
    "('role_adaptation','encoder_meta')")
(phase/'worker.py').write_text(w,encoding='utf-8')
from model import configs
keep=['T_actual_T2','T_magnitude_time','T_magnitude_dual','R_time_disjoint_estimate','R_direct_disjoint_estimate']
g=[dict(c) for c in read(old/'GRAMMAR.json') if c['id'] in keep]+configs()
assert len(g)==17
for c in g:c['line']='encoder_meta'
write(phase/'GRAMMAR.json',g)
initial=[c['id'] for c in g if c['method']!='encoder_meta' or not c['mechanism'].endswith('_pc')]
controller=(old/'controller.py').read_text(encoding='utf-8')
# Only replace the controller's line label, not method dispatch in the separate router.
controller=controller.replace("'role_adaptation'","'encoder_meta'")
for key,val in [('SOURCES',repr(['common.py','router.py','worker.py','whole_model.py','role_model.py',
    'honest_model.py','encoder_base.py','meta_model.py'])),('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start)
    controller=controller[:start]+key+'='+val+controller[end:]
start=controller.index('    mechanisms=');end=controller.index('\n',start)
controller=controller[:start]+"    mechanisms=('direct','time','dual','episodic','head_adapt','encoder_adapt','pc')"+controller[end:]
start=controller.index("            for name in (");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(keep[3:]+[c['id'] for c in g if c['method']=='encoder_meta']))+":"+controller[end:]
oldpairs=repr([(n,'whole_support_origin_v35') for n in ('W_time_deleted_risk','W_direct_deleted_risk')])
assert oldpairs in controller
controller=controller.replace(oldpairs,repr([(n,'role_origin_v36') for n in keep[3:]]))
controller=controller.replace('six_actual_V35_full_trajectories_exact=True','six_actual_V36_full_trajectories_exact=True')
controller=controller.replace('actual_role_isolation_engineering_checks_passed=True','actual_encoder_meta_engineering_checks_passed=True')
controller=controller.replace('self_and_disjoint_same_source_representation_origins_protected=True',
    'episodic_and_head_and_encoder_adaptation_origins_protected=True')
controller=controller.replace("prior=ROOT.parent/'whole_support_origin_v35'","prior=ROOT.parent/'role_origin_v36'")
(phase/'controller.py').write_text(controller,encoding='utf-8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'))
write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'TESTS.json',checks)
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
print(dict(phase=str(phase),tests=checks,grammar=len(g),initial=len(initial),training_started=False))
