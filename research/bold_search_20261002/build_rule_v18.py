"""Build a new finite rule mechanism without editing frozen predecessors."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'rule_ensemble_v18';OLD=ROOT/'natural_origin_v17';DEST=ROOT/'rule_origin_v18'
if DEST.exists():raise FileExistsError('Never recreate prepared phase')
ready=read(SOURCE/'READY.json')
if not ready['root_independent_checks']['passed'] or ready['root_independent_checks']['tests']!=26:raise ValueError('Checked rule semantics/LP required')
for name,digest in ready['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed')
prior=read(OLD/'FEEDBACK_REVIEW.json')
if not prior['all_checks_passed'] or prior['completed_unique_jobs']!=44:raise ValueError('Real V17 feedback required')
spec=importlib.util.spec_from_file_location('checked_rules',SOURCE/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
new=module.recommended_configs()
if len(new)!=6:raise ValueError('Finite six new mechanisms')
write(ROOT/'RULE_ENSEMBLE_HOMOLOGY.json',dict(scope='Actual inspected MARS and honest forest plus narrow current-repo prior search, not global novelty',
    primary='https://arxiv.org/abs/0811.1679',equations_reviewed=[6,7,10],
    inspected=[dict(path=str(ROOT/'adaptive_hinge_v8/model.py'),sha256=sha(ROOT/'adaptive_hinge_v8/model.py'),
        basis='continuous positive hinge products',objective='squared error plus ridge and term-count penalty',
        differs='Boolean interval conjunction dictionary; simultaneous sparse absolute-risk LP'),
        dict(path=str(ROOT/'honest_residual_v5/model.py'),sha256=sha(ROOT/'honest_residual_v5/model.py'),
        basis='honest partition/estimation tree neighborhood weights',objective='conditional weighted median of stored FIT residuals',
        differs='global coefficients jointly fitted across FIT rows; same-dictionary generator/refit pair')],
    isomorphic_prior_found=False,older_tree_ensembles_already_exist=True,
    no_claim_entire_history_first=True,same_dictionary_control_required=True))
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'rule_model.py');shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_rule.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from rule_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_natural',)","('test_rule',)"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    else:\n        from rule_model import create as factory\n    return factory(config)\n",encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+new
for cfg in grammar:cfg['line']='rule_absolute'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
changes={"'natural_model.py'":"'rule_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','N_gaussian_natural_time','N_gaussian_ordinary_time','N_gaussian_natural_direct']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','R_leaf_fixed_time','R_leaf_joint_time','R_path_direct']",
    "mechanisms=('direct','residual','gaussian','laplace','natural','ordinary','both')":
    "mechanisms=('direct','residual','leaf','path','interaction','linear','generator','joint','both')",
    "'natural_distribution'":"'rule_absolute'",
    "('N_gaussian_natural_time','N_gaussian_ordinary_time','N_laplace_natural_time','N_gaussian_natural_direct','N_laplace_natural_direct')":
    "('R_leaf_fixed_time','R_leaf_joint_time','R_path_joint_time','R_interaction_joint_time','R_linear_time','R_path_direct')",
    "initial_direct_origin_and_paired_ordinary_natural_controls_protected=True":"initial_direct_origin_and_same_dictionary_generator_joint_controls_protected=True",
    "'natural_distribution_boost'":"'rule_absolute_ensemble'",
    "for wave in (1,2):":"for wave in (1,2,3):",
    "stop_after_feedback_wave=3":"stop_after_feedback_wave=4"}
for before,after in changes.items():
    if before not in controller:raise ValueError('Missing anchor '+before)
    controller=controller.replace(before,after)
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\nProtected actual T2/forest, paired leaf fixed/joint and independent raw22 dual. Actual ownfold feedback orders three unseen path/interaction/linear branches.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(str(DEST))
