"""New independently frozen supervision origin, real historical controls."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'conditional_density_v16';OLD=ROOT/'oblivious_origin_v15';DEST=ROOT/'distribution_origin_v16'
if DEST.exists():raise FileExistsError('Never recreate a prepared phase')
gate=read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests']!=30:
    raise ValueError('Complete root equation/isolation checks required')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed')
previous=read(OLD/'FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs']!=50:
    raise ValueError('Actual V15 review required')
spec=importlib.util.spec_from_file_location('checked_density_model',SOURCE/'model.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
new=module.recommended_configs()
if len(new)!=5:raise ValueError('Finite five density mechanisms')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'flow_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_flow.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from flow_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_node',)","('test_flow',)"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    else:\n        from flow_model import create as factory\n    return factory(config)\n",encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+new
for cfg in grammar:cfg['line']='conditional_distribution'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
changes={
    "'node_model.py'":"'flow_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','O_fixed_direct','O_learned_direct','O_fixed_time','O_learned_time']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','F_gaussian_time','F_shared_spline_time','F_gaussian_direct']",
    "mechanisms=('direct','residual','fixed','learned','hierarchical','both')":
    "mechanisms=('direct','residual','gaussian','shared','conditional','both')",
    "'oblivious_routing'":"'conditional_distribution'",
    "('O_fixed_direct','O_learned_direct','O_fixed_time','O_learned_time','O_hier_direct','O_hier_time')":
    "('F_gaussian_time','F_shared_spline_time','F_conditional_spline_time','F_gaussian_direct','F_conditional_spline_direct')",
    "initial_direct_origin_and_paired_fixed_learned_controls_protected=True":
    "initial_direct_origin_and_affine_shared_density_controls_protected=True",
}
for before,after in changes.items():
    if before not in controller:raise ValueError('Missing anchor: '+before)
    controller=controller.replace(before,after)
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\nAffine/shared controls and raw22 direct origin are protected initially. Own-fold actual feedback orders two unobserved conditional-shape branches. All blind artifacts and real historical controls must pass before metric truth.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(str(DEST))
