"""Source-bound finite likelihood change with four actual Gaussian controls."""
import shutil
import sys
import importlib.util
from common import ROOT,read,write,sha
SOURCE=ROOT/'latent_quantile_v24';OLD=ROOT/'rank_origin_v23';DEST=ROOT/'quantile_origin_v24'
if DEST.exists():raise FileExistsError('Do not duplicate actual phase')
ready=read(SOURCE/'READY.json')
if ready['root_independent_checks']!=dict(passed=True,tests=24):raise ValueError('Model engineering gate')
for name,h in ready['sources'].items():
    if sha(SOURCE/name)!=h:raise ValueError('Checked source changed')
for name in ('field_model.py','soft_model.py','posterior_model.py','rank_model.py'):
    if sha(SOURCE/name)!=sha(OLD/'snapshot'/name):raise ValueError('Actual Gaussian dependency changed')
sys.path.insert(0,str(SOURCE));spec=importlib.util.spec_from_file_location('checked_quantile',SOURCE/'model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
DEST.mkdir()
for name in ('worker.py','launch.py','honest_model.py','publish.py','test_soft.py','test_posterior.py','test_field.py','test_rank.py'):
    shutil.copy2(OLD/name,DEST/name)
# New source receives bounded writer recovery and creation-time-first identity.
# Old frozen sources are never changed.
shutil.copy2(ROOT/'common.py',DEST/'common.py')
for name in ('field_model.py','soft_model.py','posterior_model.py','rank_model.py','primitives.py','test_primitives.py'):
    shutil.copy2(SOURCE/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'quantile_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_quantile.py').write_text((SOURCE/'test_quantile.py').read_text(encoding='utf8').replace('from model import','from quantile_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_rank','test_field','test_soft','test_posterior')","('test_primitives','test_quantile','test_rank','test_field','test_soft','test_posterior')"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    elif config['method']=='shared_field_posterior':\n        from field_model import create as factory\n    elif config['method']=='rank_field_posterior':\n        from rank_model import create as factory\n    elif config['method']=='latent_quantile_posterior':\n        from quantile_model import create as factory\n    else:\n        raise ValueError('Frozen grammar method')\n    return factory(config)\n",encoding='utf8')
names=('T_actual_T2','T_magnitude_time','T_magnitude_dual','F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform')
grammar=[dict(c) for c in read(OLD/'GRAMMAR.json') if c['id'] in names]+m.recommended_configs()
for c in grammar:c['line']='latent_quantile'
if len(grammar)!=12:raise ValueError('Finite grammar count')
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"'rank_model.py','honest_model.py'":"'rank_model.py','primitives.py','quantile_model.py','honest_model.py'",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','F_time_uniform','F_time_shared','F_direct_uniform','R_time_uniform','R_direct_uniform']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform','Q_time_raw']",
"mechanisms=('direct','residual','mean','last','fixed','uniform','shared_after_burn','both','FIT_rank')":"mechanisms=('direct','residual','mean','last','predictive_median','fixed','uniform','both','FIT_rank','raw','latent_quantile_posterior')",
"'rank_geometry'":"'latent_quantile'",
"stop_after_feedback_wave=4":"stop_after_feedback_wave=5",
"for wave in (1,2,3):":"for wave in (1,2,3,4):",
"('F_time_uniform','F_time_shared','F_direct_uniform','R_time_uniform','R_time_shared','R_time_last','R_direct_uniform','R_direct_shared')":"('F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform','Q_time_raw','Q_time_rank','Q_direct_rank','Q_time_last','Q_time_median')",
"('shared_field_posterior','rank_field_posterior')":"('shared_field_posterior','rank_field_posterior','latent_quantile_posterior')"
}
for before,after in changes.items():
    if before not in text:raise ValueError('Missing actual controller anchor '+before)
    text=text.replace(before,after)
start=text.index("    for fold in ('dev0','dev1','dev2'):\n        for name in ('F_time_uniform','F_time_shared','F_direct_uniform'):")
end=text.index("\n    write(ROOT/'PRE_METRIC_GATE.json'",start)
text=text[:start]+'''    for fold in ('dev0','dev1','dev2'):
        for name,phase in [('F_time_uniform','shared_origin_v22'),('F_direct_uniform','shared_origin_v22'),('R_time_uniform','rank_origin_v23'),('R_direct_uniform','rank_origin_v23')]:
            now=ROOT/'results'/f'inner_{name}_{fold}';prior=ROOT.parent/phase/'results'/f'inner_{name}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']):
                raise ValueError('Actual raw/rank Gaussian predictions/identity changed')
            if read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps'] or read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):
                raise ValueError('Actual Gaussian full trajectories changed')
''' +text[end:]
text=text.replace('actual_raw_V22_nine_full_trajectories_exact=True','actual_Gaussian_twelve_full_trajectories_exact=True')
(DEST/'controller.py').write_text(text,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8'),encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
write(ROOT/'LATENT_QUANTILE_PRE_FREEZE_PROTOCOL.json',dict(source_sha256=sha(DEST/'quantile_model.py'),primitive_sha256=sha(DEST/'primitives.py'),
    Gaussian_dependency_hashes_exact=True,source_tests=24,sigma_prior_shape=3,sigma_prior_rate='2*FIT sigmahat',initial_sigma_floor=1e-8,
    latents_initialized_at_sigma=True,latent_update_total_FIT_residual=True,query_latents_integrated=True,
    weighted_correlated_leaf_posterior=True,fixed_uniform_supported_fields=True,fixed_bandwidth=.1,
    three_decoders_same_actual_rank_chain=True,Gaussian_Laplace_same_actual_burn_claimed=False,
    own_fold_Bayesian_feedback_waves=4,finite_grammar_configs=12,original689_used=False,
    statuswrite_retry_copied_before_freeze=True,create_time_first_identity_copied=True,no_official_training_started=True))
print(DEST)
