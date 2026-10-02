"""Build a finite new soft representation with immutable actual hard controls."""
import importlib.util
import shutil
import sys
from common import ROOT, read, write, sha
SOURCE = ROOT / 'soft_posterior_v21'; OLD = ROOT / 'posterior_origin_v20'; DEST = ROOT / 'soft_origin_v21'
if DEST.exists(): raise FileExistsError('Never recreate prepared phase')
ready = read(SOURCE / 'READY.json')
if not ready['root_independent_checks']['passed'] or ready['root_independent_checks']['tests'] != 24:
    raise ValueError('Joint soft engineering gate')
for name, h in ready['sources'].items():
    if sha(SOURCE / name) != h: raise ValueError('Checked source changed')
if sha(SOURCE / 'posterior_model.py') != sha(OLD / 'snapshot/posterior_model.py'):
    raise ValueError('Actual V20 hard source must remain exact')
prior = read(OLD / 'FEEDBACK_REVIEW.json')
if not prior['all_checks_passed'] or prior['completed_unique_jobs'] != 50 or not prior['root_interpretation_complete']:
    raise ValueError('Complete root V20 feedback required')
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('checked_soft', SOURCE / 'model.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
new = m.recommended_configs()
if len(new) != 5: raise ValueError('Finite five soft branches')
DEST.mkdir()
for name in ('common.py', 'worker.py', 'launch.py', 'honest_model.py', 'publish.py'):
    shutil.copy2(OLD / name, DEST / name)
shutil.copy2(SOURCE / 'model.py', DEST / 'soft_model.py')
shutil.copy2(SOURCE / 'posterior_model.py', DEST / 'posterior_model.py')
shutil.copy2(SOURCE / 'METHOD.md', DEST / 'METHOD.md')
(DEST / 'test_soft.py').write_text((SOURCE / 'test_model.py').read_text(encoding='utf8').replace('from model import', 'from soft_model import'), encoding='utf8')
shutil.copy2(OLD / 'test_posterior.py', DEST / 'test_posterior.py')
(DEST / 'run_checks.py').write_text((OLD / 'run_checks.py').read_text(encoding='utf8').replace("('test_posterior',)", "('test_soft','test_posterior')"), encoding='utf8')
(DEST / 'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    elif config['method']=='posterior_additive_trees':\n        from posterior_model import create as factory\n    elif config['method']=='soft_posterior_trees':\n        from soft_model import create as factory\n    else:\n        raise ValueError('Frozen grammar method')\n    return factory(config)\n", encoding='utf8')
hard = next(c for c in read(OLD / 'GRAMMAR.json') if c['id'] == 'B_time_mean')
grammar = [dict(id='T_actual_T2', method='t2_control', target_scope='both', max_steps=32),
    dict(id='T_magnitude_time', method='honest_forest', target_scope='time', max_steps=32),
    dict(id='T_magnitude_dual', method='honest_forest', target_scope='both', max_steps=32), hard] + new
for c in grammar: c['line'] = 'soft_trees'
write(DEST / 'GRAMMAR.json', grammar)
text = (OLD / 'controller.py').read_text(encoding='utf8')
changes = {
    "'posterior_model.py','honest_model.py'": "'posterior_model.py','soft_model.py','honest_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','B_time_mean','B_time_last','B_direct_mean']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','B_time_mean','S_time_fixed','S_direct_adaptive']",
    "mechanisms=('direct','residual','mean','last','predictive_median','moving','fixed_after_burn','both')":
    "mechanisms=('direct','residual','mean','last','predictive_median','moving','fixed','adaptive_after_burn','both')",
    "'posterior_trees'": "'soft_trees'",
    "('B_time_mean','B_time_last','B_time_fixed','B_time_predictive_median','B_direct_mean','B_direct_predictive_median')":
    "('B_time_mean','S_time_fixed','S_time_adaptive','S_time_last','S_time_median','S_direct_adaptive')",
    "initial_direct_origin_and_same_chain_mean_last_controls_protected=True":
    "initial_direct_origin_actual_hard_and_fixed_soft_controls_protected=True",
    "choice['config']['method']=='posterior_additive_trees'":
    "choice['config']['method'] in ('posterior_additive_trees','soft_posterior_trees')",
}
for before, after in changes.items():
    if before not in text: raise ValueError('Missing controller anchor '+before)
    text = text.replace(before, after)
# Exact hard control gate is required before any metric truth access.
anchor = "    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,unique_blind_refits=len(checked),"
if anchor not in text: raise ValueError('Pre-metric gate anchor')
text = text.replace(anchor, """    for fold in ('dev0','dev1','dev2'):
        now=ROOT/'results'/f'inner_B_time_mean_{fold}'
        prior=ROOT.parent/'posterior_origin_v20/results'/f'inner_B_time_mean_{fold}'
        a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
        if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']):
            raise ValueError('Actual hard V20 predictions/identity changed')
        if read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps'] or read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):
            raise ValueError('Actual hard V20 full trajectory changed')
    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,unique_blind_refits=len(checked),
          actual_hard_V20_three_full_trajectories_exact=True,""")
(DEST / 'controller.py').write_text(text, encoding='utf8')
write(DEST / 'DATA_MANIFEST.json', read(OLD / 'DATA_MANIFEST.json'))
write(DEST / 'SETTINGS.json', read(ROOT / 'SETTINGS.json'))
write(DEST / 'reviewed_jobs.json', dict(reviewed=[], proposal='PROPOSAL.md'))
(DEST / 'PROPOSAL.md').write_text((SOURCE / 'METHOD.md').read_text(encoding='utf8')+'\nInitially protect actual hard, fixed soft, independent dual and strong controls. Own-inner Bayesian feedback ranks adaptive/last/median actual remaining mechanisms. No outer or official rewards.\n', encoding='utf8')
shutil.copy2(ROOT / 'SUPERVISOR.txt', DEST / 'SUPERVISOR.txt')
write(ROOT / 'SOFT_POSTERIOR_PRE_FREEZE_PROTOCOL.json', dict(
    shared_burn_treatment_declared_before_official_FIT=True,
    adaptive_tau_active_after_shared_burn_only=True, same_sweeps_not_same_likelihood_evaluations=True,
    hard_source_sha256=sha(DEST / 'posterior_model.py'), new_source_sha256=sha(DEST / 'soft_model.py'),
    no_official_training_started=True, no_query_truth_used=True))
print(str(DEST))
