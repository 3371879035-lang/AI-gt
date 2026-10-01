"""Freeze learned hinge topology growth under the actual historical protocol."""
import shutil
from common import ROOT, read, write, sha

SOURCE=ROOT/'adaptive_hinge_v8'
OLD=ROOT/'tensor_origin_v7'
DEST=ROOT/'hinge_origin_v8'
if DEST.exists():raise FileExistsError('Never reinitialize an existing phase')
gate=read(SOURCE/'READY.json')
if gate['checks']['test_count']!=12 or gate['checks']['returncode']!=0:
    raise ValueError('Actual necessary engineering gate missing')
for name,record in gate['sources'].items():
    if sha(SOURCE/name)!=record['sha256']:raise ValueError('Changed checked hinge source')
if not (OLD/'FEEDBACK_REVIEW.json').exists():raise ValueError('Previous actual feedback required')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'hinge_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
test=(SOURCE/'test_model.py').read_text(encoding='utf8')
test=test.replace('import model as m','import hinge_model as m').replace('from model import','from hinge_model import').replace('import model\n','import hinge_model as model\n')
(DEST/'test_hinge.py').write_text(test,encoding='utf8')
checks=(OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_tensor',)","('test_hinge',)")
(DEST/'run_checks.py').write_text(checks,encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    else:
        from hinge_model import create as factory
    return factory(config)
''',encoding='utf8')
base=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
      dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
      dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]
grammar=base+gate['recommended_configs']
for config in grammar:
    config['line']='adaptive_hinge'
    if 'method' not in config:config['method']='adaptive_hinge'
write(DEST/'GRAMMAR.json',grammar)
source=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"SOURCES=['common.py','router.py','worker.py','tensor_model.py','honest_model.py']":"SOURCES=['common.py','router.py','worker.py','hinge_model.py','honest_model.py']",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','T_CP_direct','T_TT_direct']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','A_linear_direct','A_shared_direct']",
"mechanisms=('cp','tt','direct','residual','forest','both')":"mechanisms=('shared','task','rate_time','direct','residual','linear')",
"'functional_tensor'":"'adaptive_hinge'",
"('T_CP_direct','T_TT_direct','T_CP_residual','T_TT_residual')":"('A_linear_direct','A_shared_direct','A_task_direct','A_rate_time','A_residual')",
"for wave in (1,2):":"for wave in (1,2,3):",
"stop_after_feedback_wave=3":"stop_after_feedback_wave=4",
"initial_direct_origins_protected=True":"initial_shared_direct_origin_protected=True",
}
for before,after in changes.items():
    if before not in source:raise ValueError('Missing reviewed controller anchor: '+before)
    source=source.replace(before,after)
(DEST/'controller.py').write_text(source,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# FIT-discovered local hinge interaction graphs

V7's 38 jobs are complete and source-bound reviewed. CP/TT direct models are substantially below actual stronger V5/T2 controls; high-order activation is often very small, while late extra training sometimes improves FIT and worsens selection. The sole new CP residual inner gain becomes -.15268938 in blind outer. No proof that more rank/epochs will solve this, no new promotable V7 model.

Historical review found existing symbolic expression-tree generation/mutation (5148 proposal events, not unique models), so guarded arithmetic expressions are not a new origin. Fixed quantile P-splines and fixed feature pairs are also old. New bounded MARS-inspired search learns mirrored hinge knots and parent interaction supports from FIT residuals, compares global refits, then actually deletes FIT-penalized leaf/subtree groups while preserving hierarchy closure. It is neither exhaustive original MARS nor an exact official-loss solver: FIT optimizes penalized log squared error; original-unit WMAPE only selects an own-inner complete-path checkpoint.

Measure direct shared-target geometry, task-specific geometry, learned rate-Time coupling and raw-field T2 residual geometry. Linear direct is a weaker mechanism control, while actual T2 and actual previous magnitude winner are the strong controls. A finite Bayesian controller absorbs own-inner real feedback relative to stronger actual controls and orders three unseen mechanisms. Graph search itself is FIT-only. All graph/count choices freeze before label-blind outer refits. No test/outer/official rewards; repeated dev folds disclosed; original689 is not exploration reward. High-risk direct exposure preserved. All five new graph-specific checkpoints get diagnostic outer refits, which do not authorize submitting a weak model. C063 source remains incomplete.
''',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
publisher=(DEST/'publish.py').read_text(encoding='utf8')
publisher=publisher.replace('Explore direct and residual functional TensorTrain and CP topologies','Learn hierarchical hinge interactions with FIT-driven growth and deletion')
publisher=publisher.replace('Add CP products and matrix-core tensor contractions with direct and lawful T2-offset origins.','Add shared, target-specific, rate-Time and residual adaptive hinge origins with real backward pruning.')
(DEST/'publish.py').write_text(publisher,encoding='utf8')
print(str(DEST))
