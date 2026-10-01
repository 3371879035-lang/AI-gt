"""Change the supervised partition target, retaining actual historical controls."""
import shutil
from common import ROOT,read,write,sha
SOURCE=ROOT/'score_partition_v6'
OLD=ROOT/'t2_offset_v4'
PREVIOUS=ROOT/'structured_residual_v5'
DEST=ROOT/'score_supervision_v6'
if DEST.exists():raise FileExistsError('Existing stage must never be reinitialized')
gate=read(SOURCE/'READY.json')
if not gate['ready'] or sha(SOURCE/'model.py')!=gate['source_sha256']['model.py']:
    raise ValueError('New source gate mismatch')
if not read(PREVIOUS/'FEEDBACK_REVIEW.json')['local_only']:
    raise ValueError('Actual previous local feedback required')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'score_model.py')
test=(SOURCE/'test_model.py').read_text(encoding='utf-8')
test=test.replace('from model import','from score_model import').replace('import model\n','import score_model as model\n')
(DEST/'test_score.py').write_text(test,encoding='utf-8')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'router.py').write_text('def create(config):\n    from score_model import create as factory\n    return factory(config)\n',encoding='utf-8')
checks=(OLD/'run_checks.py').read_text(encoding='utf-8').replace("('test_residual',)","('test_score',)")
(DEST/'run_checks.py').write_text(checks,encoding='utf-8')
grammar=[dict(id='P_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='P_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='P_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32),
         dict(id='P_time_sign',method='time_sign',target_scope='time',max_steps=32),
         dict(id='P_joint_sign',method='joint_sign',target_scope='both',max_steps=32)]
for config in grammar:config['line']='honest_score'
write(DEST/'GRAMMAR.json',grammar)
source=(OLD/'controller.py').read_text(encoding='utf-8')
changes={
"SOURCES=['common.py','router.py','worker.py','residual_model.py']":"SOURCES=['common.py','router.py','worker.py','score_model.py']",
"INITIAL=['TR_actual_T2', 'TR_random_head']":"INITIAL=['P_actual_T2','P_magnitude_time','P_magnitude_dual','P_time_sign']",
"keys=('t2_function',)":"keys=('honest_score',)",
"mechanisms=('random','head','full','imq','function')":"mechanisms=('magnitude','sign','joint','time','dual')",
"('t2_function',)":"('honest_score',)",
"[('t2_function','TR_actual_T2')]":"[('honest_score','P_actual_T2')]",
"            for role,record in [('winner',winner),('control',parent)]:":"            strongest_previous=max([r for r in choices if r['config']['method'] in ('t2_control','honest_forest')],key=lambda r:r['metrics']['score'])\n            magnitude_time=next(r for r in choices if r['config']['id']=='P_magnitude_time')\n            magnitude_dual=next(r for r in choices if r['config']['id']=='P_magnitude_dual')\n            for role,record in [('winner',winner),('control',parent),('previous_winner',strongest_previous),('magnitude_time',magnitude_time),('magnitude_dual',magnitude_dual)]:",
"        row['delta_vs_same_recipe_control']=row['metrics']['score']-control['metrics']['score']":"        row['delta_vs_same_recipe_control']=row['metrics']['score']-control['metrics']['score']\n        previous=next(item for item in rows if item['fold']==row['fold'] and item['role']=='previous_winner')\n        row['delta_vs_actual_previous_winner']=row['metrics']['score']-previous['metrics']['score']",
"              fold_deltas_vs_T2=[row['delta_vs_T2'] for row in winners],source_jobs=[row['source_job'] for row in winners]))":"              fold_deltas_vs_T2=[row['delta_vs_T2'] for row in winners],source_jobs=[row['source_job'] for row in winners],\n              mean_delta_vs_actual_previous_winner=float(np.mean([row['delta_vs_actual_previous_winner'] for row in winners])),\n              fold_deltas_vs_actual_previous_winner=[row['delta_vs_actual_previous_winner'] for row in winners]))",
}
for before,after in changes.items():
    if before not in source:raise ValueError('Missing controller anchor: '+before)
    source=source.replace(before,after)
# Actual old controls have the same fitted rules and must reproduce under new source.
anchor="    if len(control_ok)!=3 or not all(control_ok):"
verification='''    prior_controls=[]
    previous_stage=ROOT.parent/'structured_residual_v5'
    for fold in ('dev0','dev1','dev2'):
        for name,old_name in [('P_magnitude_time','H_time'),('P_magnitude_dual','H_dual')]:
            now=read(ROOT/'results'/f'inner_{name}_{fold}'/'RESULT.json')
            earlier=read(previous_stage/'results'/f'inner_{old_name}_{fold}'/'RESULT.json')
            a=dict(np.load(ROOT/'results'/f'inner_{name}_{fold}'/'prediction.npz',allow_pickle=False))
            b=dict(np.load(previous_stage/'results'/f'inner_{old_name}_{fold}'/'prediction.npz',allow_pickle=False))
            exact=np.array_equal(a['prediction'],b['prediction']) and np.array_equal(a['query_ids'],b['query_ids']) and now['steps']==earlier['steps']
            if not exact:raise ValueError('Actual magnitude control differs from previous source')
            prior_controls.append(dict(fold=fold,current_job=now['id'],previous_job=earlier['id'],exact=True,previous_model_sha256=earlier['model_sha256']))
    write(ROOT/'HISTORICAL_CONTROL_REVIEW.json',dict(actual_six_inner_controls_byte_exact=True,controls=prior_controls,local_only=True))
'''
if anchor not in source:raise ValueError('Missing exact control gate anchor')
source=source.replace(anchor,verification+anchor)
(DEST/'controller.py').write_text(source,encoding='utf-8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text('''# Change partition supervision to error-sign score

V5 actual 30 inner/12 blind refits are complete and all42 source/data/prediction/model hashes reviewed. Honest residual medians average +0.0016182302 vs matched T2, with only two folds positive and one fallback. Larger forest counts harm validation; do not deepen/add seeds to that recipe. Original-unit L1 coefficient fitting improves FIT while all six mechanisms fall back on selection. Conditional IMQ has only +0.0002355054 mixed tiny utility.

The new hypothesis changes the labels learned by tree partitions: binary sign of Time residual or four-state joint signs of Iron/Time residuals, instead of their noisy magnitudes. A separate estimation half still builds the unchanged actual residual empirical CDF and its median. Gini classification is a practical proxy, not exact generalized-forest quantile-score splitting. Joint signs share one tree geometry/estimation set for both outputs. Actual Time and dual magnitude controls, same seed/data/recipe/count, are mandatory and all six inner predictions and selected counts must be byte exact vs historical V5. Compare against that own-fold strongest previous structure, not just weaker T2.

Per-tree truth-role separation is conditional on frozen lawful T2 OOF baseline/features. Upstream teacher predictions may depend on other FIT rows from the other tree role: no end-to-end theoretical honesty or absence-of-overfitting claim. Query truth remains physically excluded. The Bayesian controller only sees own inner feedback and finite structural grammar, not outer/official rewards. Graph/epoch rules freeze before blind refits; development reuse disclosed. This is neither a complete paper implementation nor a full submission pipeline.
''',encoding='utf-8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
publisher=(DEST/'publish.py').read_text(encoding='utf-8')
publisher=publisher.replace("'DATA_MANIFEST.json'}","'DATA_MANIFEST.json','HISTORICAL_CONTROL_REVIEW.json'}")
publisher=publisher.replace('Change dual-target residual supervision to actual row-excluded T2 means','Change forest partition supervision to Time and joint absolute-loss signs')
(DEST/'publish.py').write_text(publisher,encoding='utf-8')
print(str(DEST))
