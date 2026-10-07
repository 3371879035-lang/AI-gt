"""Build a finite posterior-mechanism phase from completed actual V19 feedback."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'posterior_trees_v20';OLD=ROOT/'disjoint_origin_v19';DEST=ROOT/'posterior_origin_v20'
if DEST.exists():raise FileExistsError('Never recreate prepared phase')
ready=read(SOURCE/'READY.json')
if not ready['root_independent_checks']['passed'] or ready['root_independent_checks']['tests']!=30:raise ValueError('Sampler engineering checks')
for name,h in ready['sources'].items():
    if sha(SOURCE/name)!=h:raise ValueError('Checked source changed')
prior=read(OLD/'FEEDBACK_REVIEW.json')
if not prior['all_checks_passed'] or prior['completed_unique_jobs']!=50:raise ValueError('Complete actual V19 feedback required')
sys.path.insert(0,str(SOURCE));spec=importlib.util.spec_from_file_location('checked_posterior',SOURCE/'model.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);new=m.recommended_configs()
if len(new)!=6:raise ValueError('Finite six branches')
write(ROOT/'POSTERIOR_TREE_HOMOLOGY.json',dict(scope='Actual inspected local implementations, no global novelty claim',
    inspected=[dict(path=str(ROOT/'honest_residual_v5/model.py'),sha256=sha(ROOT/'honest_residual_v5/model.py'),
        actual='Independent per-tree honest support and conditional median residual prediction',
        distinction='No additive partial-residual Bayesian backfitting or posterior topology integration in old forest'),
        dict(path=str(OLD/'snapshot/disjoint_model.py'),sha256=sha(OLD/'snapshot/disjoint_model.py'),
        actual='Raw-target rules then independent-role global sparse absolute point estimate',
        distinction='Topology moves under an integrated leaf likelihood; posterior leaf and variance draws, retained function bank'),
        dict(path=str(ROOT/'natural_distribution_v17/model.py'),sha256=sha(ROOT/'natural_distribution_v17/model.py'),
        actual='Natural-gradient deterministic boosted conditional distributions',
        distinction='Stochastic posterior over additive tree functions, not a point conditional-density head')],
    primary_equations='BART4-18; truncated grow/prune approximation explicitly disclosed',
    external_data_or_weights=False,full_paper_or_convergence_claimed=False))
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'posterior_model.py');shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_posterior.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from posterior_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_disjoint',)","('test_posterior',)"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    else:\n        from posterior_model import create as factory\n    return factory(config)\n",encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
    dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
    dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+new
for cfg in grammar:cfg['line']='posterior_trees'
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
changes={"'disjoint_model.py','rule_ops.py','honest_model.py'":"'posterior_model.py','honest_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','D_self_leaf_time','D_disjoint_leaf_time','D_disjoint_path_direct']":
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','B_time_mean','B_time_last','B_direct_mean']",
    "mechanisms=('direct','residual','leaf','path','interaction','self','disjoint','local','joint','both')":
    "mechanisms=('direct','residual','mean','last','predictive_median','moving','fixed_after_burn','both')",
    "'disjoint_rules'":"'posterior_trees'",
    "('D_self_leaf_time','D_disjoint_leaf_time','D_local_leaf_time','D_disjoint_path_time','D_disjoint_interaction_time','D_disjoint_path_direct')":
    "('B_time_mean','B_time_last','B_time_fixed','B_time_predictive_median','B_direct_mean','B_direct_predictive_median')",
    "initial_direct_origin_and_same_dictionary_self_disjoint_estimation_controls_protected=True":
    "initial_direct_origin_and_same_chain_mean_last_controls_protected=True",
    "'disjoint_rule_absolute'":"'posterior_additive_trees'"}
for before,after in changes.items():
    if before not in text:raise ValueError('Missing anchor '+before)
    text=text.replace(before,after)
(DEST/'controller.py').write_text(text,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\nInitially protected actual strong controls, Time same-chain mean/last and raw22 direct mean. Own-inner finite feedback ranks fixed topology and predictive-median branches; no official or outer reward.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt');print(str(DEST))
