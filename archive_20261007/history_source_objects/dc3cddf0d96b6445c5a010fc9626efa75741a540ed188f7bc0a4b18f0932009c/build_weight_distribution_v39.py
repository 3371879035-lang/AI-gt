"""Prepare source/data-bound full-function integration; never launch implicitly."""
import shutil,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import read,write,sha
SOURCE=ROOT/'weight_distribution_v39';DEST=ROOT/'weight_distribution_origin_v39'
OLD=ROOT/'function_origin_v12'
if DEST.exists():raise FileExistsError('No duplicate preparation or overwrite')
for name in ('warm_model.py','honest_model.py'):
    shutil.copy2(OLD/'snapshot'/name,SOURCE/name)
shutil.copy2(ROOT/'weight_distribution_primitives_v39.py',SOURCE/'moments.py')
fixture=(ROOT/'function_preserving_v12/test_model.py').read_text(encoding='utf8')
start=fixture.index('def tiny_checkpoint(');end=fixture.index('\n\nclass SurgeryChecks')
(SOURCE/'tiny_fixture.py').write_text('import numpy as np\nimport torch\n\n'+fixture[start:end]+'\n',encoding='utf8')
DEST.mkdir()
for name in ('common.py',):
    shutil.copy2(ROOT/name,DEST/name)
for name in ('warm_model.py','honest_model.py','moments.py','tiny_fixture.py'):
    shutil.copy2(SOURCE/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'distribution_model.py')
shutil.copy2(SOURCE/'test_model.py',DEST/'test_distribution.py')
(DEST/'test_distribution.py').write_text((DEST/'test_distribution.py').read_text(encoding='utf8').replace(
    'from model import create','from distribution_model import create'),encoding='utf8')
(DEST/'router.py').write_text("""def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='weight_distribution':
        from distribution_model import create as factory
    else:raise ValueError('Unknown frozen method')
    return factory(config)
""",encoding='utf8')
worker=(OLD/'worker.py').read_text(encoding='utf8').replace(
    "job['config']['method']=='warm_t2'","job['config']['method'] in ('warm_t2','weight_distribution')")
worker=worker.replace("        write(out/'CURVES.json',history['curves'])",
    "        write(out/'CURVES.json',history['curves'])\n"
    "        write(out/'STAGES.json',history.get('stages',[]))\n"
    "        result['curves_sha256']=sha(out/'CURVES.json')\n"
    "        result['stages_sha256']=sha(out/'STAGES.json')")
(DEST/'worker.py').write_text(worker,encoding='utf8')
sys.path.insert(0,str(DEST))
from distribution_model import recommended_configs
grammar=read(OLD/'GRAMMAR.json')+recommended_configs()
for config in grammar:config['line']='weight_distribution'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
controller=controller.replace("'warm_model.py','honest_model.py'","'warm_model.py','honest_model.py','distribution_model.py','moments.py'")
initial=[c['id'] for c in grammar if c.get('decoder')!='gaussian_integral']
left=controller.index('INITIAL=');right=controller.index('\n',left)
controller=controller[:left]+'INITIAL='+repr(initial)+controller[right:]
controller=controller.replace("'function_preserving'","'weight_distribution'")
controller=controller.replace("mechanisms=('continue','expand','hidden_block','forest','both')",
    "mechanisms=('continue','expand','hidden_block','forest','both','parameter_mean','function_mean','gaussian_integral')")
controller=controller.replace("config['method']=='warm_t2'","config['method'] in ('warm_t2','weight_distribution')")
controller=controller.replace("choice['config']['method']=='warm_t2'","choice['config']['method'] in ('warm_t2','weight_distribution')")
controller=controller.replace("for wave in (1,2):","for wave in (1,2,3):")
controller=controller.replace("stop_after_feedback_wave=3","stop_after_feedback_wave=3")
role_ids=[c['id'] for c in grammar if c['method'] in ('warm_t2','weight_distribution')]
controller=controller.replace("for name in ('N_continue','N_field_expand','N_hidden_block'):","for name in "+repr(tuple(role_ids))+":")
controller=controller.replace("    checks=read(ROOT/'TESTS.json')",
    "    checks=read(ROOT/'TESTS.json')\n"
    "    if not read(ROOT/'ACTUAL_FIT_GATE.json')['passed']:raise ValueError('Actual parent/schema/exposure gate required')")
# Warm outer inputs and context must be individually verified before freezing.
controller=controller.replace("        plans[fold]=plan",
    "        for stage in ('inner','outer'):\n"
    "            if sha(plan['warm_'+stage])!=plan['warm_'+stage+'_sha256'] or sha(plan[stage+'_context'])!=plan[stage+'_context_sha256']:\n"
    "                raise ValueError('Actual lawful capsule/data binding changed')\n"
    "        warm=dict(np.load(plan['warm_outer'],allow_pickle=False))\n"
    "        if set(warm)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or set(warm['fit_ids'])&set(warm['query_ids']):raise ValueError('Warm input is not blind')\n"
    "        plans[fold]=plan")
gate=r'''
    historical_ordinary=[]
    for fold in ('dev0','dev1','dev2'):
        for name in ('N_continue','N_field_expand','N_hidden_block'):
            for stage in ('inner','outer'):
                now=ROOT/'results'/f'{stage}_{name}_{fold}'
                prior=ROOT.parent/'function_origin_v12/results'/f'{stage}_{name}_{fold}'
                a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
                if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:
                    raise ValueError('Actual V12 ordinary prediction/ID/step differs')
                if read(now/'CURVES.json')!=read(prior/'CURVES.json'):raise ValueError('Actual V12 full ordinary curves differ')
                historical_ordinary.append(dict(job=now.name,source_job=prior.name,pred_ID_step_fullcurves_exact=True))
        for config in configs():
            if config['method']!='weight_distribution':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            parent={'continue':'N_continue','expand':'N_field_expand','hidden_block':'N_hidden_block'}[config['kind']]
            ordinary=read(ROOT/'results'/f'inner_{parent}_{fold}'/'CURVES.json')
            if [row['ordinary_endpoint'] for row in read(now/'CURVES.json')]!=ordinary:
                raise ValueError('Distribution observer changed matched ordinary FIT trajectory')
            peers=[c for c in configs() if c['method']=='weight_distribution' and c['kind']==config['kind']]
            first=ROOT/'results'/f"inner_{peers[0]['id']}_{fold}"
            if read(now/'STAGES.json')!=read(first/'STAGES.json'):raise ValueError('Decoder comparisons do not share an actual bank')
    for path in sorted((ROOT/'results').glob('*/RESULT.json')):
        result=read(path)
        for artifact,key in [('CURVES.json','curves_sha256'),('STAGES.json','stages_sha256')]:
            if sha(path.parent/artifact)!=result[key]:raise ValueError('Curve/state hashes changed')
    write(ROOT/'ORDINARY_TRAJECTORY_GATE.json',dict(passed=True,historical_controls=historical_ordinary,
        all_new_inner_endpoint_curves_equal_actual_ordinary=True,
        same_actual_bank_across_decoders=True,outer_truth_not_opened=True))
'''
anchor="    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True"
if anchor not in controller:raise ValueError('Missing metric guard anchor')
controller=controller.replace(anchor,gate+'\n'+anchor)
controller=controller.replace("six_actual_historical_magnitude_controls_exact=True,query_truth_not_opened=True)",
    "six_actual_historical_magnitude_controls_exact=True,eighteen_actual_V12_full_trajectories_exact=True,\n"
    "          distribution_endpoint_and_bank_pairings_exact=True,query_truth_not_opened=True)")
(DEST/'controller.py').write_text(controller,encoding='utf8')
for name in ('DATA_MANIFEST.json','CAPSULE_GATE.json'):
    shutil.copy2(OLD/name,DEST/name)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
write(DEST/'AUDIT_PLAN.json',dict(fixed_before_any_new_training=True,
    all_artifact_source_data_model_prediction_state_curve_hashes_and_saved_inference=True,
    all_selected_bank_moments_and_decodes_reconstructed=True,
    complete_inner_trajectory_jobs=[f'inner_W_{kind}_gaussian_integral_{fold}' for kind in ('continue','expand','hidden_block') for fold in ('dev0','dev1','dev2')],
    full_trajectory_count=9,not_all_NN_trajectories=True,outer_not_policy_reward=True))
text="""# Finite weight-distribution and complete-function integration

Use the actual source-bound seven-expert own-FIT V12 capsule. Ordinary original,
expanded, and hidden-block continuations remain exact mandatory controls.
Collect initial and every epoch trainable parameter state along the same 16 epoch
AdamW trajectory; keep max eight updated-mean deviations. Compare endpoint,
parameter arithmetic mean, complete function bank mean, and eight fixed
antithetic Gaussian full-function evaluations. Product round10 restoration
happens within each decoded function, before output averaging. Iron is exact.

This changes inference parameter-state integration, not training hyperparameters.
Constant AdamW, early finite bank, actual retained-K covariance normalization,
and deterministic antithetic integration are declared adaptations; not a
calibrated Bayesian posterior, convergence proof, noise floor, or guaranteed
generalization. Parameter averaging may mimic an earlier effective checkpoint.
FIT parent is own-FIT in-sample, not OOF, as in actual V12.

Only own-fold inner selects completed checkpoint 0/2/4/8/12/16. All three
Gaussian branches are ordered by actual own-fold Bayesian inner feedback.
Grammar exhaustion is not learned stop. Freeze graph/epoch before blind refit.
Outer is reused local diagnostic, not official score. Original689 is closed.
No external data/weights, synthetic priors, RL, network inference, or test
feedback. Banks, capsules, normalization, models, and row arrays stay private.
"""
(SOURCE/'METHOD.md').write_text(text,encoding='utf8')
(DEST/'PROPOSAL.md').write_text(text,encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(json.dumps(dict(prepared=str(DEST),configs=len(grammar),protected=len(initial),
    expected_inner=3*len(grammar),training_started=False)))
