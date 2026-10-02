"""Independently freeze a finite rank-coordinate experiment with actual raw controls."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha
SOURCE=ROOT/'rank_geometry_v23';OLD=ROOT/'shared_origin_v22';DEST=ROOT/'rank_origin_v23'
if DEST.exists():raise FileExistsError('Do not recreate finite phase')
ready=read(SOURCE/'READY.json')
if ready['root_independent_checks']!=dict(passed=True,tests=20):raise ValueError('Rank source gate')
for n,h in ready['sources'].items():
    if sha(SOURCE/n)!=h:raise ValueError('Checked source changed')
for n in ('field_model.py','soft_model.py','posterior_model.py'):
    if sha(SOURCE/n)!=sha(OLD/'snapshot'/n):raise ValueError('Actual raw dependency changed')
sys.path.insert(0,str(SOURCE));spec=importlib.util.spec_from_file_location('checked_rank',SOURCE/'model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
DEST.mkdir()
for n in ('common.py','worker.py','launch.py','honest_model.py','publish.py','test_soft.py','test_posterior.py','test_field.py'):
    shutil.copy2(OLD/n,DEST/n)
for n in ('field_model.py','soft_model.py','posterior_model.py'):shutil.copy2(SOURCE/n,DEST/n)
shutil.copy2(SOURCE/'model.py',DEST/'rank_model.py');shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_rank.py').write_text((SOURCE/'test_rank.py').read_text(encoding='utf8').replace('from model import','from rank_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_field','test_soft','test_posterior')","('test_rank','test_field','test_soft','test_posterior')"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    elif config['method']=='shared_field_posterior':\n        from field_model import create as factory\n    elif config['method']=='rank_field_posterior':\n        from rank_model import create as factory\n    else:\n        raise ValueError('Frozen grammar method')\n    return factory(config)\n",encoding='utf8')
names=('T_actual_T2','T_magnitude_time','T_magnitude_dual','F_time_uniform','F_time_shared','F_direct_uniform')
grammar=[dict(c) for c in read(OLD/'GRAMMAR.json') if c['id'] in names]+m.recommended_configs()
for c in grammar:c['line']='rank_geometry'
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"'field_model.py','honest_model.py'":"'field_model.py','rank_model.py','honest_model.py'",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_fixed','F_time_uniform','F_direct_uniform']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','F_time_uniform','F_time_shared','F_direct_uniform','R_time_uniform','R_direct_uniform']",
"mechanisms=('direct','residual','mean','last','fixed','uniform','shared_after_burn','both')":"mechanisms=('direct','residual','mean','last','fixed','uniform','shared_after_burn','both','FIT_rank')",
"'shared_fields'":"'rank_geometry'",
"('S_time_fixed','F_time_uniform','F_time_shared','F_time_last','F_direct_uniform','F_direct_shared')":"('F_time_uniform','F_time_shared','F_direct_uniform','R_time_uniform','R_time_shared','R_time_last','R_direct_uniform','R_direct_shared')",
"initial_direct_origin_actual_soft_and_uniform_field_controls_protected=True":"initial_direct_origin_actual_raw_and_rank_uniform_controls_protected=True",
"('soft_posterior_trees','shared_field_posterior')":"('shared_field_posterior','rank_field_posterior')"
}
for before,after in changes.items():
    if before not in text:raise ValueError('Missing controller anchor '+before)
    text=text.replace(before,after)
start=text.index("    for fold in ('dev0','dev1','dev2'):\n        now=ROOT/'results'/f'inner_S_time_fixed_{fold}'")
end=text.index("\n    write(ROOT/'PRE_METRIC_GATE.json'",start)
text=text[:start]+'''    for fold in ('dev0','dev1','dev2'):
        for name in ('F_time_uniform','F_time_shared','F_direct_uniform'):
            now=ROOT/'results'/f'inner_{name}_{fold}'
            prior=ROOT.parent/'shared_origin_v22/results'/f'inner_{name}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']):
                raise ValueError('Actual raw V22 predictions/identity changed')
            if read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps'] or read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):
                raise ValueError('Actual raw V22 full trajectory changed')
''' +text[end:]
text=text.replace('actual_soft_V21_three_full_trajectories_exact=True','actual_raw_V22_nine_full_trajectories_exact=True')
(DEST/'controller.py').write_text(text,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8'),encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
write(ROOT/'RANK_GEOMETRY_PRE_FREEZE_PROTOCOL.json',dict(FIT_average_rank_knots_only=True,constants_point_five=True,endpoints_zero_one=True,query_tails_clamped=True,
    hard_FIT_cells_preserved=True,raw_rank_same_actual_burn_claimed=False,rank_uniform_shared_actual_burn_paired=True,
    bandwidth_point_one=True,support_normalizer_MH_unchanged=True,raw_source_sha256=sha(DEST/'field_model.py'),rank_source_sha256=sha(DEST/'rank_model.py'),
    no_official_training_started=True,no_query_truth_used=True,source_test_expectation_repair='Average ranks 1.5/3/5 normalize middle to 3/7; corrected test expectation before any official FIT training.'))
print(str(DEST))
