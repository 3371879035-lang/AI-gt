"""Finite new learning-risk line, preserving completed and active historical stages."""
import sys,shutil,time,unittest
from datetime import datetime
from common import ROOT,write,read,sha
source=ROOT/'whole_support_v35';phase=ROOT/'whole_support_origin_v35';old=ROOT/'axial_origin_v30'
if phase.exists():raise FileExistsError('Never overwrite research stage')
shutil.copy2(ROOT/'common.py',source/'common.py')
sys.path.insert(0,str(source))
import test_model
start=time.monotonic()
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_model))
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),
            seconds=time.monotonic()-start,scope='engineering algebra/isolation, not score evidence')
write(source/'TESTS.json',checks)
if not checks['passed']:raise ValueError('Whole-support gate')
method='''# Whole-support differentiable representation learning V35

Primary mechanisms: https://arxiv.org/html/1805.08136v3 section3.1/3.2,
https://github.com/bertinetto/r2d2; fixed-penalty deletion identity/PRESS:
https://pages.stat.wisc.edu/~wahba/stat860/pdf1/golub.heath.wahba.pdf.
This is our regression adaptation, not either authors' full system, not original
TabPFN-2.5 or external prior pretraining. No outside weights/data.

The project already has differentiable bayes_global/spline and local posterior
solvers, including FIT support episodes. They are not new. V35 changes the risk
to exact conditional prediction-head deletion using ALL this FIT's support,
and differentiates both the support solve and leverage correction into a feature
Transformer. Narrow audit found no all-FIT analytic head-deletion training here.
This is not a claim of project-wide first use of meta-learning or Attention.

Seven grouped numerical3-field embeddings, category, CLS, two32-D/4head feature
blocks. Head basis includes intercept, raw normalized21, FIT categories, and
32 learned coordinates. All FIT rows form support. W=(Phi'Phi+n*.01 I)^-1Phi'R.
Penalty also applies to intercept; double precision solve. h_i=phi_i'A^-1phi_i,
deleted prediction=(Phi W-h_i R_i)/(1-h_i). Fixed basis and n*.01 penalty make
this exactly the delete-one refit, not a re-scaled n-1 objective or exact-L1.

Conditional deletion only: feature representation, FIT normalization, target
units and upstream legal OOF teachers have been trained using other FIT labels.
This is neither independent validation nor end-to-end teacher label-role honesty.
Repeatedly optimizing deleted risk can itself overfit; own-inner freeze then blind
outer and actual same-fold strong history remain required. Outer/query IDs absent
from all FIT/teachers; no querytruth in worker/model/optimizer/inference.

Three origins: lawful T2 Time residual, lawful T2 both-target residual, independent
raw22 dual. This reopens Iron learning instead of leaving it fixed in every new
line. Time preserves oldIron exactly; independent raw22 ignores NaN parent slots.
Residual checkpoint0 is exactT2; any positive checkpoint adapts from full support.
Direct checkpoint0 is initial fixed-feature full-support ridge, not T2 inheritance.
No mix tuning. Query inference uses frozen FIT basis and coefficients; no query
labels, no query-batch statistics, no learned row chronology or test reverse.

Fixed random basis/control, ordinary in-sample risk, analytic deleted risk,
deleted-risk numeric PC. Same tensors/init, fixed ridge .01, lr.001/decay.0001.
Fixed basis is one static solve and no representation training, explicitly not an
equal active training budget. Ordinary/deleted/PC get400 WHOLE-FIT updates with
completed0/50/100/200/400 selection. No early-stop epoch sweep. Every step uses
all FIT rows and differentiated solve, unlike small32-query/96-support episodes.
All share .01 numeric reconstruction; PC2 steps is only differentiated latent
initialization, not extra targets. No outside or synthetic foundation tasks.

Own-fold finite Bayesian actual inner feedback ranks the three unseen PC origins.
Actual V30 controls and T2/forest matched same-fold/source recipes must reproduce.
Replay uses observed arms only; exhaustion is not learned stop, same terminals
not policy gain; dev folds reused/related worlds/noise floor uncalibrated.
No official96.53, independent final confirmation, or submission benefit claimed.
'''
(source/'METHOD.md').write_text(method,encoding='utf8')
proposal=dict(created=datetime.now().astimezone().isoformat(),status='source_engineering_passed_pending_actual_gate',
    response_to_user='Stop shallow mechanism hopping; change learning risk and use all FIT support; explore Iron too.',
    source_primary=['https://arxiv.org/html/1805.08136v3','https://github.com/bertinetto/r2d2',
                    'https://pages.stat.wisc.edu/~wahba/stat860/pdf1/golub.heath.wahba.pdf'],
    actual_negative_sources=['axial_origin_v30/ROOT_CURVE_INTERPRETATION.json',
                            'column_origin_v32/ROOT_CURVE_INTERPRETATION.json',
                            'relation_origin_v34/PRELIMINARY_FEEDBACK_REVIEW.json'],
    earlier_related_sources=['research/context_dream_20261001/context_model.py',
        'research/evening_dream_20261001/task_context_v13/local_context_model.py'],
    hypothesis='Whole-support deletion-risk representation training may transfer better than repeated small support episodes or in-sample risk.',
    cause_proven=False,not_first_differentiable_solver=True,not_complete_TabPFN=True,
    engineering_checks=checks,source_sha256=sha(source/'model.py'),training_started=False,
    official_scores_used=False,query_labels_used=False,original_confirmation_used=False,
    end_to_end_label_role_honesty_claimed=False,no_external_weights_data=True)
write(ROOT/'WHOLE_SUPPORT_ORIGIN_PROPOSAL.json',proposal)
phase.mkdir()
for a,b in [(ROOT/'common.py','common.py'),(source/'model.py','whole_model.py'),
            (old/'snapshot/axial_model.py','axial_model.py'),
            (old/'snapshot/embedding_model.py','embedding_model.py'),
            (old/'snapshot/honest_model.py','honest_model.py'),(old/'launch.py','launch.py')]:
    shutil.copy2(a,phase/b)
for name in ('METHOD.md','PROPOSAL.md'):shutil.copy2(source/'METHOD.md',phase/name)
(phase/'test_whole.py').write_text((source/'test_model.py').read_text().replace('from model import','from whole_model import'),encoding='utf8')
for name in ('test_axial.py','test_embedding.py'):shutil.copy2(old/name,phase/name)
(phase/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='numerical_embedding':
        from embedding_model import create as factory
    elif config['method']=='axial_context':
        from axial_model import create as factory
    elif config['method']=='whole_support':
        from whole_model import create as factory
    else:raise ValueError('Frozen full-support grammar')
    return factory(config)
''',encoding='utf8')
(phase/'worker.py').write_text((old/'worker.py').read_text().replace("job['config']['method']=='axial_context'",
    "job['config']['method'] in ('whole_support','axial_context')"),encoding='utf8')
from model import recommended_configs
keep=['T_actual_T2','T_magnitude_time','T_magnitude_dual','A_time_alternating_thinking','A_direct_alternating_thinking']
grammar=[dict(c) for c in read(old/'GRAMMAR.json') if c['id'] in keep]+recommended_configs()
if len(grammar)!=17:raise ValueError('Finite grammar identity')
for c in grammar:c['line']='whole_support'
write(phase/'GRAMMAR.json',grammar)
initial=[c['id'] for c in grammar if c['method']!='whole_support' or not c['mechanism'].endswith('_pc')]
controller=(old/'controller.py').read_text()
for key,val in [('SOURCES',repr(['common.py','router.py','worker.py','whole_model.py','axial_model.py','embedding_model.py','honest_model.py'])),
                ('INITIAL',repr(initial))]:
    start=controller.index(key+'=');end=controller.index('\n',start)
    controller=controller[:start]+key+'='+val+controller[end:]
controller=controller.replace("'axial_context',)","'whole_support',)").replace("('axial_context',):","('whole_support',):")
controller=controller.replace("[('axial_context','T_actual_T2')]","[('whole_support','T_actual_T2')]")
controller=controller.replace("('axial_context','numerical_embedding')","('whole_support','axial_context','numerical_embedding')")
start=controller.index('    mechanisms=');end=controller.index('\n',start)
controller=controller[:start]+"    mechanisms=('direct','time','dual','fixed_features','fit_risk','deleted_risk','pc','whole_support')"+controller[end:]
controller=controller.replace('stop_after_feedback_wave=3','stop_after_feedback_wave=4')
controller=controller.replace('for wave in (1,2):','for wave in (1,2,3):')
start=controller.index("            for name in ('E_direct_");end=controller.index('\n',start)
names=keep[3:]+[c['id'] for c in grammar if c['method']=='whole_support']
controller=controller[:start]+"            for name in "+repr(tuple(names))+":"+controller[end:]
oldpairs="[('E_direct_learned_periodic_attention','embedding_origin_v28'),('E_direct_learned_periodic_attention_pc','embedding_origin_v28')]"
newpairs=repr([(name,'axial_origin_v30') for name in keep[3:]])
if oldpairs not in controller:raise ValueError('Actual old neural trajectory gate not found')
controller=controller.replace(oldpairs,newpairs).replace('six_actual_V28_full_trajectories_exact=True,actual_induced_column_and_query_scaling_checks_passed=True',
    'six_actual_V30_full_trajectories_exact=True,actual_whole_support_gate_passed=True')
(phase/'controller.py').write_text(controller,encoding='utf8')
write(phase/'DATA_MANIFEST.json',read(old/'DATA_MANIFEST.json'));write(phase/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
write(phase/'TESTS.json',checks)
print(dict(source=str(source),phase=str(phase),tests=checks['tests'],grammar=len(grammar),initial=len(initial),
           training_started=False))
