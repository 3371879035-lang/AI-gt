"""Change supervised label roles after valid V35 overfitting evidence, not budget tuning."""
import sys,shutil,time,unittest
from datetime import datetime
from common import ROOT,read,write,sha
source=ROOT/'role_adaptation_v36';phase=ROOT/'role_origin_v36';old=ROOT/'whole_support_origin_v35'
if phase.exists():raise FileExistsError('Never overwrite phase')
sys.path.insert(0,str(source));import test_model
start=time.monotonic();r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_model))
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),seconds=time.monotonic()-start)
write(source/'TESTS.json',checks)
if not r.wasSuccessful():raise ValueError('Role isolation failed')
method='''# Disjoint representation and estimator roles V36

Primary adaptation: https://arxiv.org/html/1805.08136v3 sections3.1/3.2.
Actual V35 inner evidence: whole_support_origin_v35/INNER_PRELIMINARY_REVIEW.json.
Conditional head-deleted FIT scores reached98.8-99.3 while inner deteriorated
to92.4-95.6. Correct head deletion does NOT delete the target from representation
training. More epochs/width/ridge is not this proposal.

The project already has disjoint global-rule dictionaries/coefficients (V19)
and local posterior context/meta-solvers. Neither the generic disjoint concept nor
differentiable ridge is new. This adaptation isolates a feature Transformer's
raw official-target training from a second regression estimator's label role,
with actual SAME trained representations and equal-size self/disjoint controls.
Not claimed a complete TabPFN or original R2D2 foundation model.

Split actual FIT IDs randomly and label-blind into equal A/E (difference<=1);
ID values only canonicalize/exclude roles, not features or invented chronology.
A raw22 representation and its normalization/units see ONLY A features/targets.
Each representation update solves its own raw-target A regression and optimizes
original-unit-normalized MAE+.01 numeric reconstruction; source never reads any
parent channels or E labels. Reverse branch trains source on E, estimator on A.
Deployment averages two independent branch functions, not predictions chosen by
query labels. Pair controls reuse exact source tensors/initialization/update
trajectories and same estimation-row counts: self estimator uses its source
role labels, disjoint estimator uses opposite role labels. All source targets
are raw Iron/Time, not parent residuals dependent on estimation labels.

Only after source update checkpoint is complete, freeze source and solve its head:
Time/dual residual uses lawful own-FIT OOF offset, independent direct uses raw
official targets. Source optimizer has no gradient edge from this estimator.
T2 parent has still been trained using the full legal FIT partition; residual
pipeline is NOT end-to-end honest. The isolation claim is specifically between
source representation labels and the OTHER branch's head estimation labels.
Real query excluded from both roles and all upstream teacher FIT; outertruth
physically absent. FIT training metric combines functions, is not validation.

Same32D/group3/2blocks/ridge.01/AdamW.001/decay.0001 as fixed mechanisms, not a
parameter sweep. 400 whole-source updates, own-inner0/50/100/200/400 checkpoints;
residual0 exactT2, direct0 initial head. Source updates incremental, no restarting
from scratch per checkpoint. Optional PC paired numeric-only, sameaux. Three
origins (Time residual, both residuals, independent both targets). Six self/disjoint
origins protected; actual own-fold Bayesian feedback orders three unseen PC
origins. Finite exhaustion not learned stop; replay only observed measurements.
Actual V35 Time/direct full trajectories, six forests and actualT2 gates before
metrictruth. Reused dev folds/related views/noise floor uncalibrated explicit.
No guarantee of gain/96.53, no outside prior/data/weights, no extra final confirmation.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
write(ROOT/'ROLE_ADAPTATION_ORIGIN_PROPOSAL.json',dict(created=datetime.now().astimezone().isoformat(),
    status='implemented_checks_passed_pending_actual_FIT_gate',negative_source=str(old/'INNER_PRELIMINARY_REVIEW.json'),
    causal_hypothesis='Decouple representation-label memorization from head coefficient estimation.',
    cause_proven=False,source_raw_targets_only=True,other_role_label_isolation_scope='source representation and its normalization only',
    entire_T2_residual_pipeline_end_to_end_honest=False,prior_same_concept='disjoint_origin_v19 rules',
    independent_task='Transformer feature representation vs opposite-role regression estimator',
    tests=checks,source_sha256=sha(source/'model.py'),training_started=False))
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','role_model.py'),
            (old/'snapshot/whole_model.py','whole_model.py'),(old/'snapshot/honest_model.py','honest_model.py'),
            (old/'launch.py','launch.py')]:shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='whole_support':
        from whole_model import create as factory
    elif config['method']=='role_adaptation':
        from role_model import create as factory
    else:raise ValueError('Frozen disjoint-role grammar')
    return factory(config)
''',encoding='utf8')
w=(old/'worker.py').read_text().replace("('whole_support','axial_context')","('role_adaptation','whole_support')")
(phase/'worker.py').write_text(w,encoding='utf8')
from model import recommended_configs
keep=['T_actual_T2','T_magnitude_time','T_magnitude_dual','W_time_deleted_risk','W_direct_deleted_risk']
grammar=[dict(c) for c in read(old/'GRAMMAR.json') if c['id'] in keep]+recommended_configs()
if len(grammar)!=14:raise ValueError('Finite grammar')
for c in grammar:c['line']='role_adaptation'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='role_adaptation' or not c['mechanism'].endswith('_pc')]
controller=(old/'controller.py').read_text().replace("'whole_support'","'role_adaptation'")
for key,val in [('SOURCES',repr(['common.py','router.py','worker.py','whole_model.py','role_model.py','honest_model.py'])),
                ('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start)
    controller=controller[:start]+key+'='+val+controller[end:]
start=controller.index('    mechanisms=');end=controller.index('\n',start)
controller=controller[:start]+"    mechanisms=('direct','time','dual','self_estimate','disjoint_estimate','pc','role_adaptation')"+controller[end:]
start=controller.index("            for name in ('A_time_");end=controller.index('\n',start)
controller=controller[:start]+"            for name in "+repr(tuple(keep[3:]+[c['id'] for c in grammar if c['method']=='role_adaptation']))+":"+controller[end:]
oldpairs=repr([('A_time_alternating_thinking','axial_origin_v30'),('A_direct_alternating_thinking','axial_origin_v30')])
newpairs=repr([(name,'whole_support_origin_v35') for name in keep[3:]])
if oldpairs not in controller:raise ValueError('Historical control pairing not found')
controller=controller.replace(oldpairs,newpairs)
controller=controller.replace('six_actual_V28_full_trajectories_exact=True,actual_alternating_thinking_support_mask_checks_passed=True',
    'six_actual_V35_full_trajectories_exact=True,actual_role_isolation_engineering_checks_passed=True')
controller=controller.replace('initial_fixed_dynamic_label_difference_and_input_only_origins_protected=True',
    'self_and_disjoint_same_source_representation_origins_protected=True')
# New own phase also counts the prior finite phase's alive workers, preserving max10
# for our task while allowing independent preparation/limited concurrency.
controller=controller.replace("len(active)<max(1,maximum))",
    "len(active)+other_owned_workers()<max(1,maximum))")
where=controller.index('\ndef batch(')
controller=controller[:where]+'''
def other_owned_workers():
    prior=ROOT.parent/'whole_support_origin_v35'
    if not (prior/'LIVE.json').exists():return 0
    return sum(alive(d) for d in read(prior/'LIVE.json').get('running',{}).values())

'''+controller[where:]
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'TESTS.json',checks);write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
print(dict(phase=str(phase),tests=checks['tests'],grammar=len(grammar),initial=len(initial),training_started=False))
