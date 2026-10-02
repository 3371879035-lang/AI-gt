"""Prepare a new finite input/target-risk phase, without starting any training driver."""
import sys
import time
import shutil
import unittest
from common import ROOT, read, write, sha

source = ROOT/'pair_interpolation_v27'
phase = ROOT/'pair_origin_v27'
if phase.exists():
    raise FileExistsError('Phase already prepared; do not replace actual evidence')
previous = read(ROOT/'channel_origin_v26/FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or not previous['root_interpretation_complete']:
    raise ValueError('Previous complete audit/root review required')
sys.path.insert(0, str(source))
import model
start = time.monotonic()
result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName('test_pair'))
write(source/'CHECKS.json', dict(passed=result.wasSuccessful(), tests=result.testsRun,
                               failures=len(result.failures), errors=len(result.errors), seconds=time.monotonic()-start))
if not result.wasSuccessful():
    raise RuntimeError('Pair numerical/isolation checks failed')
write(ROOT/'PAIR_PRE_FREEZE_REPAIR.json', dict(before_official_training_and_freeze=True,
    probe='Gradient comparison tried to clone unused actual legacy pair_weight/pair_bias grads, which correctly stay None.',
    repair='Compare unused-gradient absence as well as bit-exact gradients for active parameters.',
    production_model_changed_for_this_probe=False, source_checks_passed=17))
method = '''# FIT pair interpolation V27

Input/target vicinal-risk principle: https://arxiv.org/pdf/1710.09412, Section2.
Borrow the principle only. Actual implementation is own-FIT regression MAE,
fixed alpha1/uniform per-row coefficients, and same-spout-category partners.
The synthesized rows are algebraic supervision, not observed furnace events or
external data. Other physical feature constraints need not be preserved.

Warm branches start from audited seven own-FIT actual T2 expert states.
Let b_i be in-sample own-FIT T2 Time and r_i=y_i-b_i. Train the expert-change
function g_theta at mixed raw22 features against the convex mixture of r_i.
This is residual-map interpolation, NOT the complete T2 at virtual x. Recompute
expert product coordinates after mixing raw features, retain FIT expert scales,
freeze references. Real inference keeps actual rounded Product/restored T2
arithmetic and original Iron. Parent is explicitly in-sample, not OOF.

Actual ordinary V12 continue/expanded controls have16 epochs/256-row batches;
new risk keeps identical initialization/order/update count/lr.0003/decay.003.
Separate pair RNG does not change ordinary order. Endpoint lambda1 reconstructs
ordinary losses/gradients/updates exactly. Warm checkpoints0/2/4/8/12/16 only.
Independent raw22 uniform-GLU dual uses actual V25 initialization/capacity/
FIT normalization/120 exposures/lr.002/decay1e-4/entropy.001 and own completed
0/20/40/80/120 selection. Parent slots physically ignored by independent model.

Query/outer rows never supply labels, normalization or pair choices. Fixed
refit never consumes selection. Graph and checkpoint frozen before blindouter;
actual complete control trajectories and hashes pass before metric truth.
Official receipts and original689 excluded from risk/reward/epoch selection.
Finite Bayesian order uses only measured samefold inner feedback; grammar
exhaustion and observed replay are not learned stopping or demonstrated policy
improvement. Development folds reused and noise-floor not calibrated.
'''
(source/'METHOD.md').write_text(method, encoding='utf8')
write(source/'READY.json', dict(root_independent_checks=dict(passed=True, tests=17),
    sources={n: sha(source/n) for n in ('model.py','test_pair.py','warm_model.py','sequential_model.py','METHOD.md')}))
phase.mkdir()
for name in ('warm_model.py','sequential_model.py','honest_model.py'):
    shutil.copy2(source/name, phase/name)
shutil.copy2(source/'model.py', phase/'pair_model.py')
shutil.copy2(ROOT/'common.py', phase/'common.py')
shutil.copy2(ROOT/'channel_origin_v26/launch.py', phase/'launch.py')
shutil.copy2(source/'METHOD.md', phase/'METHOD.md')
shutil.copy2(source/'METHOD.md', phase/'PROPOSAL.md')
(phase/'test_pair.py').write_text((source/'test_pair.py').read_text(encoding='utf8').replace('from model import','from pair_model import'), encoding='utf8')
(phase/'test_warm.py').write_text((ROOT/'function_preserving_v12/test_model.py').read_text(encoding='utf8').replace('from model import','from warm_model import'), encoding='utf8')
(phase/'test_sequential.py').write_text((ROOT/'sequential_attention_v25/test_sequential.py').read_text(encoding='utf8').replace('from model import','from sequential_model import'), encoding='utf8')
checks = (ROOT/'channel_origin_v26/run_checks.py').read_text(encoding='utf8').replace("('test_sequential','test_channel')", "('test_pair','test_warm','test_sequential')")
(phase/'run_checks.py').write_text(checks, encoding='utf8')
router = '''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='sequential_attention':
        from sequential_model import create as factory
    elif config['method'] in ('pair_warm','pair_direct'):
        from pair_model import create as factory
    else: raise ValueError('Frozen finite pair grammar')
    return factory(config)
'''
(phase/'router.py').write_text(router, encoding='utf8')
worker = (ROOT/'channel_origin_v26/worker.py').read_text(encoding='utf8')
worker = worker.replace("            model = create(job['config'])\n", """            model = create(job['config'])
            if job['config']['method'] in ('warm_t2','pair_warm'):
                model.bind_context(job['context'],job['context_sha256'])
                if model.capsule['audit_binding']['data_sha256']!=job['data_sha256']:
                    raise ValueError('Actual own-FIT capsule/data binding')
""")
(phase/'worker.py').write_text(worker, encoding='utf8')
import warm_model
import sequential_model
grammar = [dict(c) for c in read(ROOT/'channel_origin_v26/GRAMMAR.json') if c['method'] in ('t2_control','honest_forest')]
grammar += [dict(c) for c in warm_model.recommended_configs() if c['id'] in ('N_continue','N_field_expand')]
grammar += [dict(c) for c in sequential_model.recommended_configs() if c['id']=='S_direct_uniform']
grammar += model.recommended_configs()
for c in grammar:
    c['line'] = 'pair_interpolation'
write(phase/'GRAMMAR.json', grammar)
controller = (ROOT/'channel_origin_v26/controller.py').read_text(encoding='utf8')
controller = controller.replace("SOURCES=['common.py','router.py','worker.py','sequential_model.py','channel_model.py','honest_model.py']",
                                "SOURCES=['common.py','router.py','worker.py','warm_model.py','sequential_model.py','pair_model.py','honest_model.py']")
controller = controller.replace("INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_uniform','S_direct_uniform','S_time_sparse','S_direct_sparse','N_time_uniform_processing','N_direct_uniform_processing']",
                                "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','N_continue','N_field_expand','S_direct_uniform','M_continue']")
controller = controller.replace("'channel_normalization'", "'pair_interpolation'")
controller = controller.replace("mechanisms=('direct','time','uniform','sparse','processing','all','both','pair_interpolation')",
                                "mechanisms=('direct','continue','expand','uniform','mixup','both','pair_interpolation')")
controller = controller.replace('for wave in (1,2,3,4):', 'for wave in (1,2):')
controller = controller.replace('stop_after_feedback_wave=5', 'stop_after_feedback_wave=3')
start = controller.index('def job(')
end = controller.index('\n\ndef batch(', start)
controller = controller[:start] + '''def job(config,fold,stage,fixed=None):
    session=read(ROOT/'SESSION.json');plan=session['plans'][fold]
    jid=f'{stage}_{config["id"]}_{fold}'
    key=('warm_'+stage) if config['method'] in ('warm_t2','pair_warm') else stage
    result=dict(id=jid,config=config,fold=fold,stage=stage,fixed_steps=fixed,seed=session['seed'],
                sources=session['sources'],snapshot=session['snapshot'],data=plan[key],
                data_sha256=plan[key+'_sha256'],out=str(ROOT/'results'/jid))
    if config['method'] in ('warm_t2','pair_warm'):
        result.update(context=plan[stage+'_context'],context_sha256=plan[stage+'_context_sha256'])
    return result
''' + controller[end:]
controller = controller.replace("('S_time_uniform','S_time_sparse','S_direct_uniform','S_direct_sparse','N_time_uniform_processing','N_time_sparse_processing','N_time_sparse_all','N_direct_uniform_processing','N_direct_sparse_processing','N_direct_sparse_all')",
                                "('N_continue','N_field_expand','S_direct_uniform','M_continue','M_field_expand','M_direct_uniform')")
controller = controller.replace("        if sha(plan['outer'])!=plan['outer_sha256'] or result['data_sha256']!=plan['outer_sha256']:",
                                "        data_key='warm_outer' if choice['config']['method'] in ('warm_t2','pair_warm') else 'outer'\n        if sha(plan[data_key])!=plan[data_key+'_sha256'] or result['data_sha256']!=plan[data_key+'_sha256']:")
controller = controller.replace("('sequential_attention','pair_interpolation')", "('sequential_attention','pair_warm','pair_direct')")
controller = controller.replace("np.load(plan['outer'],allow_pickle=False));pred=", "np.load(plan[data_key],allow_pickle=False));pred=")
start = controller.index("    for fold in ('dev0','dev1','dev2'):\n        for name in ('S_time_uniform'")
end = controller.index("\n    write(ROOT/'PRE_METRIC_GATE.json'", start)
controller = controller[:start]+'''    for fold in ('dev0','dev1','dev2'):
        for name,priorphase in [('N_continue','function_origin_v12'),('N_field_expand','function_origin_v12'),('S_direct_uniform','sequential_origin_v25')]:
            now=ROOT/'results'/f'inner_{name}_{fold}'
            prior=ROOT.parent/priorphase/'results'/f'inner_{name}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:
                raise ValueError('Actual ordinary risk control changed')
            if read(now/'CURVES.json')!=read(prior/'CURVES.json'):
                raise ValueError('Actual ordinary complete FIT curves changed')
            if name=='S_direct_uniform' and read(now/'STAGES.json')!=read(prior/'STAGES.json'):
                raise ValueError('Actual ordinary full update events changed')
        for current,priorname in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
            if read(ROOT/'results'/f'inner_{current}_{fold}'/'CURVES.json')!=read(ROOT.parent/'score_supervision_v6/results'/f'inner_{priorname}_{fold}'/'CURVES.json'):
                raise ValueError('Actual forest full trajectories changed')
''' + controller[end:]
controller = controller.replace('actual_V25_twelve_full_trajectories_exact=True', 'nine_actual_ordinary_full_trajectories_exact=True')
controller = controller.replace('actual_paired_initialization_FIT_exposure_exact=True', 'actual_endpoint_gradients_FIT_exposure_checked=True')
if "'channel_model.py'" in controller:
    raise ValueError('Old source reference retained')
(phase/'controller.py').write_text(controller, encoding='utf8')
write(phase/'DATA_MANIFEST.json', read(ROOT/'function_origin_v12/DATA_MANIFEST.json'))
write(phase/'SETTINGS.json', read(ROOT/'SETTINGS.json'))
write(phase/'reviewed_jobs.json', dict(reviewed=[], proposal='PROPOSAL.md'))
shutil.copy2(ROOT/'SUPERVISOR.txt', phase/'SUPERVISOR.txt')
proposal = read(ROOT/'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json')
proposal.update(status='implemented_source_checked_pending_actual_FIT_gate', implemented=True,
                engineering_checked=True, source_tests=17, model_source_sha256=sha(phase/'pair_model.py'),
                next_action='Actual FIT-only short matched endpoint controls then independent source freeze and finite dynamic parallel phase.')
write(ROOT/'PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json', proposal)
print(dict(phase_prepared=str(phase), source_tests=17, actual_FIT_gate_complete=False, training_started=False))
