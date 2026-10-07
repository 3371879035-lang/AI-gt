"""Prepare finite shared field experiments, preserving actual V21 controls."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'shared_split_v22';OLD=ROOT/'soft_origin_v21';DEST=ROOT/'shared_origin_v22'
if DEST.exists():raise FileExistsError('Do not recreate finite phase')
ready=read(SOURCE/'READY.json')
if not ready['root_independent_checks']['passed'] or ready['root_independent_checks']['tests']!=24:raise ValueError('Field source gate')
for n,h in ready['sources'].items():
    if sha(SOURCE/n)!=h:raise ValueError('Checked source changed')
for n in ('soft_model.py','posterior_model.py'):
    if sha(SOURCE/n)!=sha(OLD/'snapshot'/n):raise ValueError('Actual V21 dependency changed')
review=read(OLD/'FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or not review['root_interpretation_complete'] or review['completed_unique_jobs']!=50:raise ValueError('Complete prior review')
sys.path.insert(0,str(SOURCE));spec=importlib.util.spec_from_file_location('checked_field',SOURCE/'model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
new=m.recommended_configs();DEST.mkdir()
for n in ('common.py','worker.py','launch.py','honest_model.py','publish.py','test_soft.py','test_posterior.py'):
    shutil.copy2(OLD/n,DEST/n)
for n in ('soft_model.py','posterior_model.py'):shutil.copy2(SOURCE/n,DEST/n)
shutil.copy2(SOURCE/'model.py',DEST/'field_model.py');shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_field.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from field_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_soft','test_posterior')","('test_field','test_soft','test_posterior')"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    elif config['method']=='soft_posterior_trees':\n        from soft_model import create as factory\n    elif config['method']=='shared_field_posterior':\n        from field_model import create as factory\n    else:\n        raise ValueError('Frozen grammar method')\n    return factory(config)\n",encoding='utf8')
oldsoft=next(c for c in read(OLD/'GRAMMAR.json') if c['id']=='S_time_fixed')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32),oldsoft]+new
for c in grammar:c['line']='shared_fields'
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"'posterior_model.py','soft_model.py','honest_model.py'":"'posterior_model.py','soft_model.py','field_model.py','honest_model.py'",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','B_time_mean','S_time_fixed','S_direct_adaptive']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_fixed','F_time_uniform','F_direct_uniform']",
"mechanisms=('direct','residual','mean','last','predictive_median','moving','fixed','adaptive_after_burn','both')":"mechanisms=('direct','residual','mean','last','fixed','uniform','shared_after_burn','both')",
"'soft_trees'":"'shared_fields'",
"('B_time_mean','S_time_fixed','S_time_adaptive','S_time_last','S_time_median','S_direct_adaptive')":"('S_time_fixed','F_time_uniform','F_time_shared','F_time_last','F_direct_uniform','F_direct_shared')",
"initial_direct_origin_actual_hard_and_fixed_soft_controls_protected=True":"initial_direct_origin_actual_soft_and_uniform_field_controls_protected=True",
"('posterior_additive_trees','soft_posterior_trees')":"('soft_posterior_trees','shared_field_posterior')",
"f'inner_B_time_mean_{fold}'":"f'inner_S_time_fixed_{fold}'",
"'posterior_origin_v20/results'":"'soft_origin_v21/results'",
"Actual hard V20 predictions/identity changed":"Actual soft V21 predictions/identity changed",
"Actual hard V20 full trajectory changed":"Actual soft V21 full trajectory changed",
"actual_hard_V20_three_full_trajectories_exact":"actual_soft_V21_three_full_trajectories_exact"
}
for before,after in changes.items():
    if before not in text:raise ValueError('Missing controller anchor '+before)
    text=text.replace(before,after)
(DEST/'controller.py').write_text(text,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\nProtect actual soft, uniform-field Time/direct and historical strong controls. Ownfold actual Bayesian feedback selects shared-Time/direct/last unseen branches.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
write(ROOT/'SHARED_FIELD_PRE_FREEZE_PROTOCOL.json',dict(
    field_update_after_identical_uniform_burn=True,bandwidth_fixed_point_one=True,
    support_normalizers_corrected=True,count_current_topologies_only=True,
    actual_soft_source_sha256=sha(DEST/'soft_model.py'),new_source_sha256=sha(DEST/'field_model.py'),
    no_official_training_started=True,no_query_truth_used=True,
    field_prior_alpha_per_dimension=.25,no_concentration_grid=True))
print(str(DEST))
