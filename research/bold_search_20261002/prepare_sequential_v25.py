"""Finalize verified V24, then prepare a source-checked finite V25 phase."""
import importlib.util
import shutil
import sys
import time
import unittest
from common import ROOT,read,write,sha

OLD=ROOT/'quantile_origin_v24'; SRC=ROOT/'sequential_attention_v25'; DEST=ROOT/'sequential_origin_v25'
if DEST.exists(): raise FileExistsError('Actual phase cannot be initialized twice')
review=read(OLD/'FEEDBACK_REVIEW.json'); done=read(OLD/'AUDIT_COMPLETED.json')
if not done['complete'] or not review['all_checks_passed'] or review['completed_unique_jobs']!=68:
    raise ValueError('Independent V24 audit incomplete')
review.update(root_interpretation_complete=True,promotion_requires_root_interpretation=False,
    causal_findings=[
        'All complete FIT-only Gaussian and augmented chains, latent/scales/events, saved inference and 68 artifacts independently reconstructed; valid negative result.',
        'All new Time roles choose0 across three folds. Switching likelihood or median decoding did not produce stronger local predictions.',
        'Rank Laplace direct is below same-fold strong parent by .594534/1.014285/.717714 points. Both fitting and representation remain relevant; not proved all overfitting.',
        'Augmented latent, scale, topology and function states truly move; not inactive solver. Finite chain convergence and noise floor are not proved.',
        'Same-chain averaging improves last draw, but median vs mean changes less than .0004 points in inner. No reason for more posterior-parameter sweeps.',
        'Learned/static terminal replay equal; finite grammar and related dev worlds do not prove policy improvement. Original689 remains sealed.',
        'Next changes end-to-end representation: preceding-state sparse feature masks and explicit cross-step feature reuse, with paired controls. Causal hypothesis unproved.'
    ])
write(OLD/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json')
entry=dict(phase=str(OLD),unique_RESULT_count=68,failed=0,feedback_review_sha256=sha(OLD/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(OLD/'reviewed_jobs.json'))
registry['phases']=[e for e in registry['phases'] if e['phase']!=str(OLD)]+[entry]
total=sum(e['unique_RESULT_count'] for e in registry['phases'])
if total!=1079: raise ValueError('Actual registry count drift')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
proposal=read(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json')
proposal.update(independent_prior_audit_pending=False,prior_audit_complete=True,actual_source=str(OLD/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(OLD/'FEEDBACK_REVIEW.json'))
proposal['evidence'][0]='V24 complete36inner+32blind,0trainingfail; complete FIT-only reconstruction audit and root interpretation passed. Gaussian twelve and forest/T2 controls exact before outer metric truth.'
proposal['declared_protocol'].update(width=32,decision_width=16,decision_steps=3,epochs=120,checkpoints=[0,20,40,80,120],
    lr=.002,weight_decay=.0001,entropy_coefficient=.001,normalization='FIT standardization + row-wise LayerNorm; declared replacement for paper BatchNorm',
    precision='float64 one CPU thread; no minibatch query statistics',initial_output='zero head: Time exact lawful T2; direct FIT median')
sys.path.insert(0,str(SRC))
spec=importlib.util.spec_from_file_location('model',SRC/'model.py');module=importlib.util.module_from_spec(spec);sys.modules['model']=module;spec.loader.exec_module(module)
start=time.monotonic();result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName('test_sequential'))
write(SRC/'CHECKS.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),seconds=time.monotonic()-start))
if not result.wasSuccessful(): raise RuntimeError('Necessary source checks failed')
write(ROOT/'SEQUENTIAL_PRE_FREEZE_REPAIR.json',dict(test_probe_repaired_before_official_training=True,
    failed_probe='One fixed mask column is inactive and has zero derivative; not evidence of broken state path.',
    correct_probe='Nonconstant weighted sum across all second-step mask columns exposes derivatives to initial and previous private GLUs.',
    source_model_changed=False,all12_final_checks_passed=True,old_frozen_source_changed=False))
method='''# Sequential feature attention V25

From-scratch adaptation of TabNet (https://arxiv.org/pdf/1908.07442, pp.3-5/Fig.4).
Three sample-conditioned sparsemax masks use preceding feature-transformer state.
Reuse branch multiplies the prior by gamma-mask, gamma=1.5. Shared two GLUs and
two private GLUs per step process masked standardized raw fields. Sum ReLU
decision states, then zero-initialized linear output. Width32, decision16.

Uniform, sparse no-reuse, and sparse reuse share actual initialization and budget
within each origin. Fixed 120 fullbatch FIT AdamW steps, lr.002, decay1e-4;
MAE normalized by FIT target means + .001 mean mask entropy. Checkpoints
0/20/40/80/120 only own inner chooses. Uniform entropy constant; attention
parameters registered identically but unused by the uniform branch.

Adaptations: FIT standardization and row-wise LayerNorm rather than paper
BatchNorm/ghost-BN; MAE rather than paper MSE. Small fixed capacity, float64,
one CPU thread. This is not complete author TabNet nor pretrained TabPFN.
Raw22 independent direct dual ignores parent slots. Time residual uses legal
row-excluded FIT T2 and same-FIT query T2 only as offset; original Iron exact.
Frozen refit never touches selection. Query rows do not supply any normalization
statistics or targets. Own-inner graph/epoch freeze precedes blind outer metrics.
Source/private weights/events bound by hashes. Reused development folds and
uncalibrated noise floor remain limitations. Finite Bayesian scheduling changes
branch order from real own-inner feedback; no arbitrary-source self-research,
no proved policy improvement or learned stop, no official scores as reward.
'''
(SRC/'METHOD.md').write_text(method,encoding='utf8')
write(SRC/'READY.json',dict(root_independent_checks=dict(passed=True,tests=12),
    sources={n:sha(SRC/n) for n in ('model.py','test_sequential.py','METHOD.md')}))
DEST.mkdir()
for n in ('worker.py','launch.py','honest_model.py'): shutil.copy2(OLD/n,DEST/n)
shutil.copy2(ROOT/'common.py',DEST/'common.py')
shutil.copy2(SRC/'model.py',DEST/'sequential_model.py');shutil.copy2(SRC/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_sequential.py').write_text((SRC/'test_sequential.py').read_text(encoding='utf8').replace('from model import','from sequential_model import'),encoding='utf8')
checks=(OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_primitives','test_quantile','test_rank','test_field','test_soft','test_posterior')","('test_sequential',)")
(DEST/'run_checks.py').write_text(checks,encoding='utf8')
(DEST/'router.py').write_text("def create(config):\n    if config['method'] in ('t2_control','honest_forest'):\n        from honest_model import create as factory\n    elif config['method']=='sequential_attention':\n        from sequential_model import create as factory\n    else: raise ValueError('Frozen grammar method')\n    return factory(config)\n",encoding='utf8')
grammar=[dict(c) for c in read(OLD/'GRAMMAR.json') if c['method'] in ('t2_control','honest_forest')]+module.recommended_configs()
for c in grammar:c['line']='sequential_attention'
write(DEST/'GRAMMAR.json',grammar)
text=(OLD/'controller.py').read_text(encoding='utf8')
text=text.replace("SOURCES=['common.py','router.py','worker.py','posterior_model.py','soft_model.py','field_model.py','rank_model.py','primitives.py','quantile_model.py','honest_model.py']","SOURCES=['common.py','router.py','worker.py','sequential_model.py','honest_model.py']")
text=text.replace("INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform','Q_time_raw']","INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','S_time_uniform','S_direct_uniform','S_time_sparse','S_direct_sparse']")
text=text.replace("'latent_quantile'","'sequential_attention'")
text=text.replace("mechanisms=('direct','residual','mean','last','predictive_median','fixed','uniform','both','FIT_rank','raw','latent_quantile_posterior')","mechanisms=('direct','time','uniform','sparse','reuse','both','sequential_attention')")
text=text.replace('stop_after_feedback_wave=5','stop_after_feedback_wave=3').replace('for wave in (1,2,3,4):','for wave in (1,2):')
text=text.replace("('F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform','Q_time_raw','Q_time_rank','Q_direct_rank','Q_time_last','Q_time_median')","('S_time_uniform','S_time_sparse','S_time_reuse','S_direct_uniform','S_direct_sparse','S_direct_reuse')")
text=text.replace("('shared_field_posterior','rank_field_posterior','latent_quantile_posterior')","('sequential_attention',)")
start=text.index("    for fold in ('dev0','dev1','dev2'):\n        for name,phase in [('F_time_uniform'")
end=text.index("\n    write(ROOT/'PRE_METRIC_GATE.json'",start)
text=text[:start]+'''    for fold in ('dev0','dev1','dev2'):
        for origin in ('time','direct'):
            cs=[read(ROOT/'results'/f'inner_S_{origin}_{mode}_{fold}'/'CURVES.json') for mode in ('uniform','sparse','reuse')]
            if len({c[0]['initial_parameter_sha256'] for c in cs})!=1 or len({c[0]['preprocessing_sha256'] for c in cs})!=1:
                raise ValueError('Paired initialization/preprocessing changed')
            for mode,c in zip(('uniform','sparse','reuse'),cs):
                stages=read(ROOT/'results'/f'inner_S_{origin}_{mode}_{fold}'/'STAGES.json')
                if len(stages)!=120 or not all(e['actual_FIT_rows']==stages[0]['actual_FIT_rows'] for e in stages):
                    raise ValueError('Paired FIT exposure budget changed')
        for current,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
            if read(ROOT/'results'/f'inner_{current}_{fold}'/'CURVES.json')!=read(ROOT.parent/'score_supervision_v6/results'/f'inner_{old}_{fold}'/'CURVES.json'):
                raise ValueError('Actual strong historical full curves changed')
''' +text[end:]
text=text.replace('actual_Gaussian_twelve_full_trajectories_exact=True','actual_paired_initialization_FIT_exposure_exact=True')
(DEST/'controller.py').write_text(text,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'));write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text(method,encoding='utf8');shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
proposal.update(status='implemented_source_checked_pending_actual_FIT_gate',implemented=True,engineering_checked=True,
    model_source_sha256=sha(DEST/'sequential_model.py'),source_tests=12,prior_total_actual_unique_jobs_reviewed=1079,
    next_action='Run actual FIT-only paired mechanism checks, independently freeze, launch dynamic finite research.')
write(ROOT/'SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json',proposal)
c=read(ROOT/'CURRENT_PHASE.json');c.update(status='complete_independently_reviewed_not_promoted',audit_alive=False,
    independent_new_phase_review_complete=True,total_actual_unique_jobs_reviewed=1079,next_origin_real_training_started=False)
write(ROOT/'CURRENT_PHASE.json',c)
print(dict(phase_prepared=str(DEST),source_tests=12,prior_jobs_reviewed=1079,training_started=False))
