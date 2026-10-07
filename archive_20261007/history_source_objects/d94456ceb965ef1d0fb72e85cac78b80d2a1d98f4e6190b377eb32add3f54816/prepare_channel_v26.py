"""Checked FIT-normalization source and exact old neural controls; no repeated phase."""
import importlib.util
import shutil
import sys
import time
import unittest
from common import ROOT,read,write,sha
SRC=ROOT/'channel_normalization_v26';OLD=ROOT/'sequential_origin_v25';DEST=ROOT/'channel_origin_v26'
if DEST.exists():raise FileExistsError('Do not initialize twice')
if sha(SRC/'sequential_model.py')!=sha(OLD/'snapshot/sequential_model.py'):raise ValueError('Actual parent source changed')
sys.path.insert(0,str(SRC));spec=importlib.util.spec_from_file_location('model',SRC/'model.py');m=importlib.util.module_from_spec(spec);sys.modules['model']=m;spec.loader.exec_module(m)
start=time.monotonic();checks=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName('test_channel'))
write(SRC/'CHECKS.json',dict(passed=checks.wasSuccessful(),tests=checks.testsRun,failures=len(checks.failures),errors=len(checks.errors),seconds=time.monotonic()-start))
if not checks.wasSuccessful():raise RuntimeError('Source checks')
method='''# FIT channel normalization V26

Borrow per-channel FC-normalization-GLU from TabNet Figure4, train from scratch
on own official FIT. Shared linear/affine tensors remain exactly equal to V25
initialization, with distinct population buffers for initial and each masked
input stream. Biased population variance, eps1e-5, no EMA/ghostBN claim.
Private GLUs have their own population statistics. Processing-only retains
the actual rowwise attentive normalization; all also changes attentive logits
to FIT-channel normalization. Uniform/sparse processing, sparse all; Time
residual and independent raw22 direct. No failed reuse/width/epoch/seed grid.

Each optimization forward sees only FIT. At every checkpoint, with current
weights recalibrate using FIT features only and freeze buffers before eval.
Recalibration cannot change optimizer parameters. Queries never update
statistics, regardless of batch grouping or features. Exact frozen owninner
step refit cannot inspect selection. Width32/decision16/3steps,120epochs,
0/20/40/80/120 checkpoints, MAE+.001entropy,lr.002,decay1e-4 unchanged.

All actual V25 uniform/sparse Time/direct controls use identical source and
must reproduce full curves/events/ID/pred/step. All candidate linear/affine
initializations and parameter counts equal paired V25 parents; added buffers
are explicitly declared. Strong T2 and forest controls precede outer metric
truth. Different normalization preserves different coordinates; actual
performance and the reason for the previous failure remain unproved.
No externalweights/data, querytruth, original689, official score or RL.
Limited ownfold Bayesian scheduling orders actual finite branches, no claim
of complete paper implementation, arbitrary-source self-study, learned stop
or policy improvement. Development folds are reused; noise floor uncalibrated.
'''
(SRC/'METHOD.md').write_text(method,encoding='utf8')
write(SRC/'READY.json',dict(root_independent_checks=dict(passed=True,tests=16),
    sources={n:sha(SRC/n) for n in ('model.py','sequential_model.py','test_channel.py','METHOD.md')}))
DEST.mkdir()
for n in ('common.py','worker.py','launch.py','honest_model.py','sequential_model.py','test_sequential.py'):shutil.copy2(OLD/n,DEST/n)
shutil.copy2(SRC/'model.py',DEST/'channel_model.py');shutil.copy2(SRC/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_channel.py').write_text((SRC/'test_channel.py').read_text(encoding='utf8').replace('from model import','from channel_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_sequential',)","('test_sequential','test_channel')"),encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    elif config['method']=='sequential_attention':\n        from sequential_model import create as factory\n    elif config['method']=='channel_normalization':\n        from channel_model import create as factory\n    else:raise ValueError('Frozen grammar method')\n    return factory(config)\n",encoding='utf8')
names=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_uniform','S_time_sparse','S_direct_uniform','S_direct_sparse']
grammar=[dict(c) for c in read(OLD/'GRAMMAR.json') if c['id'] in names]+m.recommended_configs()
for c in grammar:c['line']='channel_normalization'
if len(grammar)!=13:raise ValueError('Finite grammar')
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
text=text.replace("SOURCES=['common.py','router.py','worker.py','sequential_model.py','honest_model.py']","SOURCES=['common.py','router.py','worker.py','sequential_model.py','channel_model.py','honest_model.py']")
text=text.replace("INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_uniform','S_direct_uniform','S_time_sparse','S_direct_sparse']","INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_uniform','S_direct_uniform','S_time_sparse','S_direct_sparse','N_time_uniform_processing','N_direct_uniform_processing']")
text=text.replace("'sequential_attention'","'channel_normalization'")
# The method gate must cover both actual old and new neural event trajectories.
text=text.replace("if choice['config']['method'] in ('channel_normalization',)","if choice['config']['method'] in ('sequential_attention','channel_normalization')")
text=text.replace("mechanisms=('direct','time','uniform','sparse','reuse','both','channel_normalization')","mechanisms=('direct','time','uniform','sparse','processing','all','both','channel_normalization')")
text=text.replace('stop_after_feedback_wave=3','stop_after_feedback_wave=5').replace('for wave in (1,2):','for wave in (1,2,3,4):')
text=text.replace("('S_time_uniform','S_time_sparse','S_time_reuse','S_direct_uniform','S_direct_sparse','S_direct_reuse')","('S_time_uniform','S_time_sparse','S_direct_uniform','S_direct_sparse','N_time_uniform_processing','N_time_sparse_processing','N_time_sparse_all','N_direct_uniform_processing','N_direct_sparse_processing','N_direct_sparse_all')")
start=text.index("    for fold in ('dev0','dev1','dev2'):\n        for origin in ('time','direct'):")
end=text.index("\n    write(ROOT/'PRE_METRIC_GATE.json'",start)
text=text[:start]+'''    for fold in ('dev0','dev1','dev2'):
        for name in ('S_time_uniform','S_time_sparse','S_direct_uniform','S_direct_sparse'):
            now=ROOT/'results'/f'inner_{name}_{fold}';prior=ROOT.parent/'sequential_origin_v25/results'/f'inner_{name}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:
                raise ValueError('Actual LN neural control changed')
            if read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):
                raise ValueError('Actual LN full trajectory changed')
        for origin in ('time','direct'):
            parent=read(ROOT/'results'/f'inner_S_{origin}_uniform_{fold}'/'CURVES.json')[0]
            for mode,scheme in [('uniform','processing'),('sparse','processing'),('sparse','all')]:
                dest=ROOT/'results'/f'inner_N_{origin}_{mode}_{scheme}_{fold}'
                cs=read(dest/'CURVES.json');events=read(dest/'STAGES.json')
                if cs[0]['initial_parameter_sha256']!=parent['initial_parameter_sha256'] or cs[0]['preprocessing_sha256']!=parent['preprocessing_sha256'] or len(events)!=120:
                    raise ValueError('Actual shared initialization/FIT exposure')
                if not all(c['FIT_recalibration_parameters_unchanged'] and not c['normalization']['query_statistics_used'] for c in cs):
                    raise ValueError('FIT recalibration isolation')
        for current,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
            if read(ROOT/'results'/f'inner_{current}_{fold}'/'CURVES.json')!=read(ROOT.parent/'score_supervision_v6/results'/f'inner_{old}_{fold}'/'CURVES.json'):
                raise ValueError('Actual historical forest full curves changed')
''' +text[end:]
text=text.replace('actual_paired_initialization_FIT_exposure_exact=True','actual_V25_twelve_full_trajectories_exact=True,actual_paired_initialization_FIT_exposure_exact=True')
(DEST/'controller.py').write_text(text,encoding='utf8')
for name in ('DATA_MANIFEST.json','SETTINGS.json'):write(DEST/name,read(OLD/name))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text(method,encoding='utf8');shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
p=read(ROOT/'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json');p.update(status='implemented_source_checked_pending_actual_FIT_gate',implemented=True,engineering_checked=True,
    source_tests=16,actual_source_model_sha256=sha(DEST/'channel_model.py'),actual_V25_source_exact=True,
    normalization_affine_parameters_shared_per_module=True,stream_statistics_separate=True,
    next_action='Real FIT-only population and parent trajectory checks; independent freeze and finite parallel run.')
write(ROOT/'CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json',p)
print(dict(actual_phase_prepared=str(DEST),source_tests=16,training_started=False))
