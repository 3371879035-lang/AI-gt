"""Prepare a new function topology and origin, retaining actual stronger controls."""
import shutil
import importlib.util
import sys
from common import ROOT, read, write, sha

SOURCE = ROOT / 'functional_tensor_v7'
OLD = ROOT / 't2_offset_v4'
PREVIOUS = ROOT / 'score_supervision_v6'
DEST = ROOT / 'tensor_origin_v7'
if DEST.exists():
    raise FileExistsError('Never reinitialize a prepared or running phase')
gate = read(SOURCE / 'READY.json')
hashes = gate.get('sources', gate.get('source_sha256', {}))
tests = gate.get('tiny_tests', {})
if not isinstance(hashes, dict) or not hashes or tests.get('passed', 0) != 9 or tests.get('failed', 1) != 0:
    raise ValueError('Actual source checks and hashes required')
for name, digest in hashes.items():
    if sha(SOURCE / name) != digest:
        raise ValueError('Changed checked source: ' + name)
feedback = read(PREVIOUS / 'FEEDBACK_REVIEW.json')
if not feedback['valid'] or feedback['counts']['total_RESULT'] != 25:
    raise ValueError('Actual completed V6 feedback required')
spec = importlib.util.spec_from_file_location('checked_tensor_source', SOURCE / 'model.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
recommended = module.recommended_configs()
new = [dict(c) for c in recommended if c['id'] != 'T_actual_T2']
if {c['id'] for c in new} != {'T_CP_direct', 'T_TT_direct', 'T_CP_residual', 'T_TT_residual'}:
    raise ValueError('Expected four declared topologies/origins, not parameter variants')
grammar = [dict(id='T_actual_T2', method='t2_control', target_scope='both', max_steps=32),
           dict(id='T_magnitude_time', method='honest_forest', target_scope='time', max_steps=32),
           dict(id='T_magnitude_dual', method='honest_forest', target_scope='both', max_steps=32)] + new
for cfg in grammar:
    cfg['line'] = 'functional_tensor'
DEST.mkdir()
for name in ('common.py', 'worker.py', 'launch.py', 'publish.py'):
    shutil.copy2(OLD / name, DEST / name)
shutil.copy2(SOURCE / 'model.py', DEST / 'tensor_model.py')
shutil.copy2(ROOT / 'honest_residual_v5/model.py', DEST / 'honest_model.py')
shutil.copy2(SOURCE / 'METHOD.md', DEST / 'METHOD.md')
test = (SOURCE / 'test_model.py').read_text(encoding='utf-8')
test = test.replace('from model import', 'from tensor_model import').replace('import model\n', 'import tensor_model as model\n')
(DEST / 'test_tensor.py').write_text(test, encoding='utf-8')
(DEST / 'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control', 'honest_forest'):
        from honest_model import create as factory
    else:
        from tensor_model import create as factory
    return factory(config)
''', encoding='utf-8')
checks = (OLD / 'run_checks.py').read_text(encoding='utf-8').replace("('test_residual',)", "('test_tensor',)")
(DEST / 'run_checks.py').write_text(checks, encoding='utf-8')
write(DEST / 'GRAMMAR.json', grammar)
source = (OLD / 'controller.py').read_text(encoding='utf-8')
changes = {
    "SOURCES=['common.py','router.py','worker.py','residual_model.py']": "SOURCES=['common.py','router.py','worker.py','tensor_model.py','honest_model.py']",
    "INITIAL=['TR_actual_T2', 'TR_random_head']": "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','T_CP_direct','T_TT_direct']",
    "keys=('t2_function',)": "keys=('functional_tensor',)",
    "mechanisms=('random','head','full','imq','function')": "mechanisms=('cp','tt','direct','residual','forest','both')",
    "('t2_function',)": "('functional_tensor',)",
    "[('t2_function','TR_actual_T2')]": "[('functional_tensor','T_actual_T2')]",
    'def propose(fold):': 'def propose(fold, wave):',
    "    reward=np.array([record['delta_vs_T2'] for record in records])": "    strongest_previous=max(record['metrics']['score'] for record in records if record['config']['method'] in ('t2_control','honest_forest'))\n    reward=np.array([record['metrics']['score']-strongest_previous for record in records])",
    'stop_after_feedback_wave=2': 'stop_after_feedback_wave=3',
    "(fold+'_DECISION.json')": "(fold+'_DECISION_'+str(wave)+'.json')",
    "actual_source_jobs=[record['id'] for record in records],posterior=mean.tolist(),": "actual_source_jobs=[record['id'] for record in records],posterior=mean.tolist(),\n          reward_reference='actual strongest own-inner historical magnitude/T2 control',\n          initial_direct_origins_protected=True,finite_grammar_exhaustion_not_learned_stop=True,",
    "            for role,record in [('winner',winner),('control',parent)]:": "            previous=max([r for r in choices if r['config']['method'] in ('t2_control','honest_forest')],key=lambda r:r['metrics']['score'])\n            roles=[('winner',winner),('control',parent),('previous_winner',previous)]\n            for name in ('T_CP_direct','T_TT_direct','T_CP_residual','T_TT_residual'):\n                roles.append((name,next(r for r in choices if r['config']['id']==name)))\n            for role,record in roles:",
    "        row['delta_vs_same_recipe_control']=row['metrics']['score']-control['metrics']['score']": "        row['delta_vs_same_recipe_control']=row['metrics']['score']-control['metrics']['score']\n        previous=next(item for item in rows if item['fold']==row['fold'] and item['role']=='previous_winner')\n        row['delta_vs_actual_previous_winner']=row['metrics']['score']-previous['metrics']['score']",
    "              fold_deltas_vs_T2=[row['delta_vs_T2'] for row in winners],source_jobs=[row['source_job'] for row in winners]))": "              fold_deltas_vs_T2=[row['delta_vs_T2'] for row in winners],source_jobs=[row['source_job'] for row in winners],\n              mean_delta_vs_actual_previous_winner=float(np.mean([row['delta_vs_actual_previous_winner'] for row in winners])),\n              fold_deltas_vs_actual_previous_winner=[row['delta_vs_actual_previous_winner'] for row in winners]))",
    "        decision=read(ROOT/'policy'/(fold+'_DECISION_'+str(wave)+'.json'))\n        for name in decision['program']['branch_order']:\n            learned.extend(record for record in records if record['config']['id']==name)": "        for wave in (1,2):\n            decision=read(ROOT/'policy'/(fold+'_DECISION_'+str(wave)+'.json'))\n            for name in decision['program']['branch_order']:\n                learned.extend(record for record in records if record['config']['id']==name)",
    "        additional=[]\n        for fold in session['plans']:\n            additional.extend(job(config,fold,'inner') for config in propose(fold))\n        second=batch(additional,'own_fold_feedback_branches')": "        feedback_waves=[]\n        for wave in (1,2):\n            additional=[]\n            for fold in session['plans']:\n                additional.extend(job(config,fold,'inner') for config in propose(fold,wave))\n            feedback_waves.append(batch(additional,'own_fold_feedback_'+str(wave)))",
    "waves=[first,second,third]": "waves=[first,*feedback_waves,third]",
}
for before, after in changes.items():
    if before not in source:
        raise ValueError('Missing reviewed controller anchor: ' + before)
    source = source.replace(before, after)
anchor = "    if len(control_ok)!=3 or not all(control_ok):"
verification = '''    historical=[]
    earlier_stage=ROOT.parent/'score_supervision_v6'
    for fold in ('dev0','dev1','dev2'):
        for current,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
            now=read(ROOT/'results'/f'inner_{current}_{fold}'/'RESULT.json')
            prior=read(earlier_stage/'results'/f'inner_{old}_{fold}'/'RESULT.json')
            a=dict(np.load(ROOT/'results'/f'inner_{current}_{fold}'/'prediction.npz',allow_pickle=False))
            b=dict(np.load(earlier_stage/'results'/f'inner_{old}_{fold}'/'prediction.npz',allow_pickle=False))
            exact=np.array_equal(a['prediction'],b['prediction']) and np.array_equal(a['query_ids'],b['query_ids']) and now['steps']==prior['steps']
            if not exact:raise ValueError('Stronger historical magnitude control changed')
            historical.append(dict(fold=fold,current=now['id'],prior=prior['id'],exact=True,prior_model_sha256=prior['model_sha256']))
    write(ROOT/'HISTORICAL_CONTROL_REVIEW.json',dict(six_actual_magnitude_controls_exact=True,controls=historical,local_only=True))
'''
if anchor not in source:
    raise ValueError('Historical control gate anchor absent')
source = source.replace(anchor, verification + anchor)
(DEST / 'controller.py').write_text(source, encoding='utf-8')
write(DEST / 'DATA_MANIFEST.json', read(OLD / 'DATA_MANIFEST.json'))
write(DEST / 'SETTINGS.json', read(ROOT / 'SETTINGS.json'))
write(DEST / 'reviewed_jobs.json', dict(reviewed=[], proposal='PROPOSAL.md'))
(DEST / 'PROPOSAL.md').write_text('''# Full-signal functional tensor origins

V6 has 25 completed source-bound jobs and no failures. Its sign-partition winner equals the old winners on two folds and loses .0154507852 on the third; mean -.0051502617 against its actual stronger V5 parent. Stop that sign recipe. Earlier enlarged Attention memorization, local pair basis, fixed ANOVA kernels and tangent corrections did not establish strong-parent gains. No claim that lack of higher interactions alone caused all failures.

Change the function class to learned univariate cores contracted across all22 official scalar fields. CP factor products and TensorTrain matrix-core contractions are genuinely different low-rank topologies. Direct origins learn full log-positive Iron/Time without reading either T2-mean column; residual origins use caller-audited row-excluded T2 OOF. FIT-only centers/scales/units, bounded training, positive finite outputs and explicit save/load checks apply. This borrows functional tensor ideas (arxiv.org/abs/1801.00885), not a full paper reproduction or external pretrained model.

The direct CP and TT origins have protected first exposure. The finite Bayesian model absorbs own-inner feedback relative to the actual strongest magnitude/T2 control, chooses the order of two residual origins, and absorbs the next actual result before its next choice. Finite exhaustion determines stop; small related replay worlds, no calibrated noise floor or demonstrated policy advantage. Do not call it arbitrary-code self-research or a seed sweep.

All four graph-specific inner checkpoints freeze before blind refits, including unsuccessful high-risk origins for diagnosis. They remain research-only unless evidence supports promotion. Six actual V5 magnitude inner controls must reproduce exactly, plus three actual outer T2 controls. Outer truth is absent from worker inputs; official scores are metadata only. Reused development folds disclosed; original689 is not exploration reward. C063 source is still unavailable, so no claim of beating C063. Full production export is a separate engineering gate.
''', encoding='utf-8')
shutil.copy2(ROOT / 'SUPERVISOR.txt', DEST / 'SUPERVISOR.txt')
publisher = (DEST / 'publish.py').read_text(encoding='utf-8')
publisher = publisher.replace("'DATA_MANIFEST.json'}", "'DATA_MANIFEST.json','HISTORICAL_CONTROL_REVIEW.json'}")
publisher = publisher.replace('Change dual-target residual supervision to actual row-excluded T2 means', 'Explore direct and residual functional TensorTrain and CP topologies')
(DEST / 'publish.py').write_text(publisher, encoding='utf-8')
print(str(DEST))
