"""Build a new immutable-routing phase after independent source checks."""
import importlib.util
import shutil
import sys
from common import ROOT, read, write, sha

SOURCE = ROOT/'oblivious_tables_v15'
OLD = ROOT/'local_linear_origin_v11'
DEST = ROOT/'oblivious_origin_v15'
if DEST.exists():
    raise FileExistsError('Never recreate a prepared phase')
gate = read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests'] != 24:
    raise ValueError('Actual routing checks required')
for name, digest in gate['sources'].items():
    if sha(SOURCE/name) != digest:
        raise ValueError('Checked source changed')
previous = read(ROOT/'adaptive_origin_v14/FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs'] != 56:
    raise ValueError('Actual complete V14 review required')
spec = importlib.util.spec_from_file_location('checked_routing_model', SOURCE/'model.py')
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
new = module.recommended_configs()
if len(new) != 6:
    raise ValueError('Expected finite six routing recipes')
DEST.mkdir()
for name in ('common.py', 'worker.py', 'launch.py', 'honest_model.py', 'publish.py'):
    shutil.copy2(OLD/name, DEST/name)
shutil.copy2(SOURCE/'model.py', DEST/'node_model.py')
shutil.copy2(SOURCE/'METHOD.md', DEST/'METHOD.md')
(DEST/'test_node.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import', 'from node_model import'), encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_llf',)", "('test_node',)"), encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control', 'honest_forest'):
        from honest_model import create as factory
    else:
        from node_model import create as factory
    return factory(config)
''', encoding='utf8')
grammar = [dict(id='T_actual_T2', method='t2_control', target_scope='both', max_steps=32),
           dict(id='T_magnitude_time', method='honest_forest', target_scope='time', max_steps=32),
           dict(id='T_magnitude_dual', method='honest_forest', target_scope='both', max_steps=32)] + new
for cfg in grammar:
    cfg['line'] = 'oblivious_routing'
write(DEST/'GRAMMAR.json', grammar)
controller = (OLD/'controller.py').read_text(encoding='utf8')
changes = {
    "'llf_model.py'": "'node_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','L_time_mean','L_time_linear_L2','L_direct_L2']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','O_fixed_direct','O_learned_direct','O_fixed_time','O_learned_time']",
    "mechanisms=('direct','residual','constant','linear','l2','smooth_l1','both')":
    "mechanisms=('direct','residual','fixed','learned','hierarchical','both')",
    "'local_linear_forest'": "'oblivious_routing'",
    "('L_direct_L2','L_time_mean','L_time_linear_L2','L_time_smooth','L_dual_smooth')":
    "('O_fixed_direct','O_learned_direct','O_fixed_time','O_learned_time','O_hier_direct','O_hier_time')",
    "initial_direct_origin_and_paired_constant_linear_controls_protected=True":
    "initial_direct_origin_and_paired_fixed_learned_controls_protected=True",
}
for before, after in changes.items():
    if before not in controller:
        raise ValueError('Missing controller anchor: '+before)
    controller = controller.replace(before, after)
# Require the real short FIT controls before binding immutable source hashes.
anchor = "    checks=read(ROOT/'TESTS.json')"
if anchor not in controller:
    raise ValueError('Missing prepare gate anchor')
controller = controller.replace(anchor,
    "    actual=read(ROOT/'ACTUAL_PRE_FREEZE_GATE.json')\n"
    "    if not actual['passed']:raise ValueError('Actual FIT engineering controls missing')\n" + anchor)
(DEST/'controller.py').write_text(controller, encoding='utf8')
write(DEST/'DATA_MANIFEST.json', read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json', read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json', dict(reviewed=[], proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+
    '\nInitial paired fixed/learned tables and actual T2/forest parents are protected. '
    'Only own-inner actual feedback selects the next unobserved hierarchical direct/residual branch. '
    'Finite exhaustion, related replay worlds, and uncalibrated noise floor are disclosed. '
    'All artifacts and actual forest controls pass the pre-metric gate before outer truth.\n', encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt', DEST/'SUPERVISOR.txt')
print(str(DEST))
