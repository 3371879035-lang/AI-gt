"""Separate profiled additive heads from FIT-orthogonal learned TT interactions."""
import shutil
from common import ROOT, read, write, sha

SOURCE=ROOT/'orthogonal_tensor_v8'
OLD=ROOT/'tensor_origin_v7'
DEST=ROOT/'orthogonal_origin_v9'
if DEST.exists():raise FileExistsError('Never reinitialize a prepared phase')
gate=read(SOURCE/'READY.json')
if gate['tests']['passed']<9 or gate['tests']['failed']:
    raise ValueError('Actual source engineering checks required')
if not gate.get('root_independent_checks',{}).get('passed'):
    raise ValueError('Root independent source checks required before freeze')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed: '+name)
review=read(ROOT/'hinge_origin_v8/FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=44:
    raise ValueError('Actual completed hinge feedback required')
new=gate['recommended_configs']
expected={'O_TT_original_direct','O_TT_orthogonal_direct','O_TT_orthogonal_residual',
          'O_Additive_profile_direct','O_Additive_profile_residual'}
if {c['id'] for c in new}!=expected:
    raise ValueError('Require actual old TT, profiled additive and interaction origins')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'orthogonal_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
test=(SOURCE/'test_model.py').read_text(encoding='utf8')
test=test.replace('import model as m','import orthogonal_model as m').replace('from model import','from orthogonal_model import').replace('import model\n','import orthogonal_model as model\n')
(DEST/'test_orthogonal.py').write_text(test,encoding='utf8')
checks=(OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_tensor',)","('test_orthogonal',)")
(DEST/'run_checks.py').write_text(checks,encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    else:
        from orthogonal_model import create as factory
    return factory(config)
''',encoding='utf8')
base=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
      dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
      dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]
grammar=base+new
for config in grammar:config['line']='orthogonal_tensor'
write(DEST/'GRAMMAR.json',grammar)
source=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"SOURCES=['common.py','router.py','worker.py','tensor_model.py','honest_model.py']":"SOURCES=['common.py','router.py','worker.py','orthogonal_model.py','honest_model.py']",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','T_CP_direct','T_TT_direct']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','O_TT_original_direct','O_Additive_profile_direct','O_TT_orthogonal_direct']",
"mechanisms=('cp','tt','direct','residual','forest','both')":"mechanisms=('orth','tt','additive','direct','residual','forest','both')",
"'functional_tensor'":"'orthogonal_tensor'",
"('T_CP_direct','T_TT_direct','T_CP_residual','T_TT_residual')":"('O_TT_original_direct','O_Additive_profile_direct','O_TT_orthogonal_direct','O_Additive_profile_residual','O_TT_orthogonal_residual')",
"initial_direct_origins_protected=True":"initial_direct_origins_and_additive_mechanism_control_protected=True",
}
for before,after in changes.items():
    if before not in source:raise ValueError('Missing reviewed controller anchor: '+before)
    source=source.replace(before,after)
anchor="    write(ROOT/'HISTORICAL_CONTROL_REVIEW.json',dict(six_actual_magnitude_controls_exact=True,controls=historical,local_only=True))"
replacement='''    tensor_history=[]
    for fold in ('dev0','dev1','dev2'):
        for stage in ('inner','outer'):
            current=ROOT/'results'/f'{stage}_O_TT_original_direct_{fold}'
            prior=ROOT.parent/'tensor_origin_v7/results'/f'{stage}_T_TT_direct_{fold}'
            now=read(current/'RESULT.json');earlier=read(prior/'RESULT.json')
            a=dict(np.load(current/'prediction.npz',allow_pickle=False))
            b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            exact=np.array_equal(a['prediction'],b['prediction']) and np.array_equal(a['query_ids'],b['query_ids']) and now['steps']==earlier['steps']
            curves_exact=read(current/'CURVES.json')==read(prior/'CURVES.json')
            if not exact or not curves_exact:raise ValueError('Actual original TT history differs')
            tensor_history.append(dict(fold=fold,stage=stage,current=now['id'],prior=earlier['id'],prediction_ID_steps_and_curves_exact=True,prior_prediction_sha256=earlier['prediction_sha256']))
    write(ROOT/'HISTORICAL_CONTROL_REVIEW.json',dict(six_actual_magnitude_controls_exact=True,controls=historical,six_actual_original_TT_controls_exact=True,tensor_controls=tensor_history,local_only=True))'''
if anchor not in source:raise ValueError('Missing actual control gate')
source=source.replace(anchor,replacement)
(DEST/'controller.py').write_text(source,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# FIT-orthogonal functional TensorTrain with profiled original-unit heads

Actual V7 direct CP/TT is below stronger T2/magnitude ancestors. Additive state often dominates TT by two orders of magnitude, but this is a hypothesis rather than a proved cause. V8 hinge graphs beat a weak linear control, not stronger T2; its selected new residual has no surviving hinges and is only a linear correction which fails transfer. Stop that correction rather than sweeping knots or steps.

Change representation and supervision jointly: FIT-frozen finite additive basis, learned TT contraction projected off that declared span, FIT-only normalization, and differentiable finite-IRLS original-unit heads. Include identical additive-only profiled heads in direct and lawful T2-offset origins. They isolate head improvements from learned TT interactions; neither control is allowed to masquerade as higher-order gain. Compare exact old TT inner/outer predictions and curves, actual stronger magnitude controls and exact T2. No guarantee this bounded family improves; approximate IRLS is not an exact L1 optimum, and positivity floors must be inspected.

Protected first exposure: direct new TT and matching additive-only head. Two residual mechanisms are ordered by an own-fold Bayesian model using actual inner feedback relative to the strongest actual historical T2/magnitude score. Limited related-world replay, finite grammar exhaustion rather than learned stop, and uncalibrated noise floor must be disclosed. No official/outer feedback enters fit, checkpoint choice or policy rewards. Original689 remains outside exploration rewards; reused development folds disclosed. Graph/config and selected step freeze before label-blind outer FIT refits. C063 complete source unavailable: these cannot claim a C063 local improvement. Full production export is a separate gate.
''',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
publisher=(DEST/'publish.py').read_text(encoding='utf8')
publisher=publisher.replace('Explore direct and residual functional TensorTrain and CP topologies','Separate profiled additive heads from orthogonal functional tensor interactions')
publisher=publisher.replace('Add CP products and matrix-core tensor contractions with direct and lawful T2-offset origins.','Add FIT-only orthogonal TensorTrain and additive-only profiled-head mechanisms with exact old TT controls.')
(DEST/'publish.py').write_text(publisher,encoding='utf8')
print(str(DEST))
