"""Finite parameter-tree distribution mechanism with unchanged actual controls."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'natural_distribution_v17';OLD=ROOT/'distribution_origin_v16';DEST=ROOT/'natural_origin_v17'
if DEST.exists():raise FileExistsError('Never recreate a prepared phase')
gate=read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests']!=24:raise ValueError('Complete root checks')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed')
previous=read(OLD/'FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs']!=44:raise ValueError('Actual V16 review required')
spec=importlib.util.spec_from_file_location('checked_natural_model',SOURCE/'model.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
new=module.recommended_configs()
if len(new)!=5:raise ValueError('Finite five mechanisms')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'natural_model.py');shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_natural.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from natural_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_flow',)","('test_natural',)"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    else:\n        from natural_model import create as factory\n    return factory(config)\n",encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+new
for cfg in grammar:cfg['line']='natural_distribution'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
changes={
    "'flow_model.py'":"'natural_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','F_gaussian_time','F_shared_spline_time','F_gaussian_direct']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','N_gaussian_natural_time','N_gaussian_ordinary_time','N_gaussian_natural_direct']",
    "mechanisms=('direct','residual','gaussian','shared','conditional','both')":
    "mechanisms=('direct','residual','gaussian','laplace','natural','ordinary','both')",
    "'conditional_distribution'":"'natural_distribution'",
    "('F_gaussian_time','F_shared_spline_time','F_conditional_spline_time','F_gaussian_direct','F_conditional_spline_direct')":
    "('N_gaussian_natural_time','N_gaussian_ordinary_time','N_laplace_natural_time','N_gaussian_natural_direct','N_laplace_natural_direct')",
    "initial_direct_origin_and_affine_shared_density_controls_protected=True":
    "initial_direct_origin_and_paired_ordinary_natural_controls_protected=True",
}
for before,after in changes.items():
    if before not in controller:raise ValueError('Missing anchor: '+before)
    controller=controller.replace(before,after)
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\nActual T2/forest and paired Gaussian natural/ordinary Time controls plus direct Gaussian are initially protected. Only actual own-fold feedback orders two unseen Laplace branches.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(str(DEST))
