"""Build finite matched label-role experiments from real V18 feedback."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'disjoint_rules_v19';OLD=ROOT/'rule_origin_v18';DEST=ROOT/'disjoint_origin_v19'
if DEST.exists():raise FileExistsError('Never recreate prepared phase')
ready=read(SOURCE/'READY.json')
if not ready['root_independent_checks']['passed'] or ready['root_independent_checks']['tests']!=26:raise ValueError('Role/LP checks required')
for name,digest in ready['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed')
prior=read(OLD/'FEEDBACK_REVIEW.json')
if not prior['all_checks_passed'] or prior['completed_unique_jobs']!=50:raise ValueError('Complete actual V18 feedback required')
sys.path.insert(0,str(SOURCE));spec=importlib.util.spec_from_file_location('checked_disjoint',SOURCE/'model.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);new=m.recommended_configs()
if len(new)!=6:raise ValueError('Finite six mechanisms')
write(ROOT/'DISJOINT_RULE_HOMOLOGY.json',dict(scope='Actual inspected local implementation, no global novelty claim',
    inspected=[dict(path=str(ROOT/'honest_residual_v5/model.py'),sha256=sha(ROOT/'honest_residual_v5/model.py'),
        actual='Per-tree partition/estimation on parent residuals then conditional median across support',
        distinction='Whole dictionary raw-target generation in one role, joint global coefficient solve on other role'),
        dict(path=str(ROOT/'next_mechanisms_v2/snapshot/rfm_model.py'),sha256=sha(ROOT/'next_mechanisms_v2/snapshot/rfm_model.py'),
        actual='Held-support teachers and gradient geometry',distinction='No AGOP/kernel metric updates; raw-target path dictionary and independent LP'),
        dict(path=str(OLD/'snapshot/rule_model.py'),sha256=sha(OLD/'snapshot/rule_model.py'),
        actual='Same FIT labels generate and fit path rules',distinction='Disjoint labels and swapped roles, equal estimator budget paired control')],
    theoretical_honesty_claimed=False,upstream_parent_excluded_from_generator_targets=True,
    odd_n_protocol_disclosed_before_actual_training=True,all_FIT_generator_roles_assigned=True,
    all_FIT_labels_used_in_coefficient_fit_when_odd=False))
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'disjoint_model.py');shutil.copy2(SOURCE/'rule_ops.py',DEST/'rule_ops.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_disjoint.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from disjoint_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_rule',)","('test_disjoint',)"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    else:\n        from disjoint_model import create as factory\n    return factory(config)\n",encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+new
for cfg in grammar:cfg['line']='disjoint_rules'
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
changes={"'rule_model.py','honest_model.py'":"'disjoint_model.py','rule_ops.py','honest_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','R_leaf_fixed_time','R_leaf_joint_time','R_path_direct']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','D_self_leaf_time','D_disjoint_leaf_time','D_disjoint_path_direct']",
    "mechanisms=('direct','residual','leaf','path','interaction','linear','generator','joint','both')":
    "mechanisms=('direct','residual','leaf','path','interaction','self','disjoint','local','joint','both')",
    "'rule_absolute'":"'disjoint_rules'",
    "('R_leaf_fixed_time','R_leaf_joint_time','R_path_joint_time','R_interaction_joint_time','R_linear_time','R_path_direct')":
    "('D_self_leaf_time','D_disjoint_leaf_time','D_local_leaf_time','D_disjoint_path_time','D_disjoint_interaction_time','D_disjoint_path_direct')",
    "initial_direct_origin_and_same_dictionary_generator_joint_controls_protected=True":
    "initial_direct_origin_and_same_dictionary_self_disjoint_estimation_controls_protected=True",
    "'rule_absolute_ensemble'":"'disjoint_rule_absolute'"}
for before,after in changes.items():
    if before not in text:raise ValueError('Missing anchor '+before)
    text=text.replace(before,after)
(DEST/'controller.py').write_text(text,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\nInitially protected strong actual T2/forest, same dictionary self/disjoint and raw22 independent dual. Three unseen local/path/interaction branches ordered only by their own actual inner feedback.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt');print(str(DEST))
