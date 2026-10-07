"""Prepare genuine FIT direction/function pursuit against fixed-direction controls."""
import importlib.util
import shutil
import sys
from common import ROOT, read, write, sha

SOURCE=ROOT/'oblique_pursuit_v10'
OLD=ROOT/'tensor_origin_v7'
DEST=ROOT/'oblique_origin_v10'
if DEST.exists():raise FileExistsError('Never reinitialize prepared/running/completed phase')
gate=read(SOURCE/'READY.json')
checks=gate.get('root_independent_checks',{})
if not checks.get('passed') or checks.get('tests',0)<12:
    raise ValueError('Actual independent root source checks required')
hashes=gate.get('sources',gate.get('files',{}))
for name in ('model.py','test_model.py','METHOD.md'):
    digest=hashes[name]
    if isinstance(digest,dict):digest=digest['sha256']
    if sha(SOURCE/name)!=digest:raise ValueError('Changed checked source: '+name)
previous=read(ROOT/'orthogonal_origin_v9/FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs']!=44:
    raise ValueError('Actual completed V9 feedback required')
spec=importlib.util.spec_from_file_location('checked_oblique_source',SOURCE/'model.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
new=module.recommended_configs()
expected={'P_axis_direct','P_fixed_pca_direct','P_learned_stagewise','P_learned_corrective','P_T2_residual'}
if {c['id'] for c in new}!=expected:raise ValueError('Expected five structural recipes')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'oblique_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
test=(SOURCE/'test_model.py').read_text(encoding='utf8')
test=test.replace('from model import','from oblique_model import').replace('import model\n','import oblique_model as model\n').replace("patch('model.","patch('oblique_model.")
(DEST/'test_oblique.py').write_text(test,encoding='utf8')
checks_source=(OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_tensor',)","('test_oblique',)")
(DEST/'run_checks.py').write_text(checks_source,encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    else:
        from oblique_model import create as factory
    return factory(config)
''',encoding='utf8')
base=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
      dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
      dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]
grammar=base+new
for config in grammar:
    config['line']='oblique_pursuit'
    if 'method' not in config:config['method']='oblique_pursuit'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"SOURCES=['common.py','router.py','worker.py','tensor_model.py','honest_model.py']":"SOURCES=['common.py','router.py','worker.py','oblique_model.py','honest_model.py']",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','T_CP_direct','T_TT_direct']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','P_axis_direct','P_fixed_pca_direct','P_learned_corrective']",
"mechanisms=('cp','tt','direct','residual','forest','both')":"mechanisms=('axis','fixed_pca','stagewise','corrective','direct','residual','forest','both')",
"'functional_tensor'":"'oblique_pursuit'",
"('T_CP_direct','T_TT_direct','T_CP_residual','T_TT_residual')":"('P_axis_direct','P_fixed_pca_direct','P_learned_stagewise','P_learned_corrective','P_T2_residual')",
"initial_direct_origins_protected=True":"initial_corrective_direct_origin_and_fixed_direction_controls_protected=True",
}
for before,after in changes.items():
    if before not in controller:raise ValueError('Missing reviewed controller anchor: '+before)
    controller=controller.replace(before,after)
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# FIT-learned oblique ridge functions with global correction

V9 completed 24 inner and20 unique blind refits, all independently audited. Orthogonal TT direct beats actual legacy TT and its additive-only head controls but stays below actual strong T2/magnitude ancestors; all residual recipes choose step0. This is real family-level representation evidence, not a new strong-parent improvement. Stop that unchanged residual recipe, preserve the interaction lesson.

Historical B013 reads four PCA/sliced-moment directions once then freezes them; it has actual negative results. A9/24 historical learned-projection report has51 configurations with inaccessible source, so whole-history absence of this mechanism cannot be established. This finite next line uses original-unit FIT loss to really change projection directions together with natural-spline functions, accepts actual lower penalized FIT objectives after coefficient re-solves, and revisits older directions. Axis and fixed-PCA controls use the same nonlinear function capacity. Compare stagewise birth-only direction updates with global corrective direction/function revisits. A lawful row-excluded T2-offset origin is distinct from the full-signal direct origins; no separate task-direction heads are implemented or claimed.

The declared finite IRLS coefficient elimination is approximate, not exact L1 or the complete original PPR/BayesianPPR algorithm. Root review identified a penalty-gradient factor mismatch before any real training or freeze; source engineering checks require the declared objective and solve to agree. Fixed query refits entirely discard selection. Knots/statistics/birth/pruning/direction search/coefficients use FIT only; selection only chooses a completed path checkpoint. Direct physically ignores two T2 slots. Source/config/selected count freeze before label-blind outer FIT relearning of directions and knots. Query truth stays absent from workers and original689 never enters exploration rewards. Development folds are reused; no no-overfitting proof is claimed.

Protected first exposure: actual T2/forest controls, axis/PCA function-capacity controls, and high-risk learned-corrective direct origin. The finite own-fold Bayesian controller uses actual inner feedback relative to the strongest actual historical control to choose two unseen stagewise/residual branches in sequence. Grammar exhaustion determines stop; related-world observed-arm replay and uncalibrated noise floor are disclosed, not full arbitrary-code self-research. Public evidence excludes trained direction vectors/knots/coefficients and row data. No official-minus-local comparison, outside data/weights, RL or network inference. C063 source remains missing. Complete production export is a separate engineering gate.
''',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
publisher=(DEST/'publish.py').read_text(encoding='utf8')
publisher=publisher.replace('Explore direct and residual functional TensorTrain and CP topologies','Fit oblique ridge directions and nonlinear functions with global corrective updates')
publisher=publisher.replace('Add CP products and matrix-core tensor contractions with direct and lawful T2-offset origins.','Add FIT-only original-unit oblique pursuit with matched axis/PCA and actual T2/magnitude controls.')
(DEST/'publish.py').write_text(publisher,encoding='utf8')
print(str(DEST))
