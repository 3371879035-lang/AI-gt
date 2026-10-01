"""Reuse independently audited, lawful own-FIT capsules in a new frozen phase."""
from pathlib import Path
import shutil
from common import ROOT,read,write,sha

SOURCE=ROOT/'neighborhood_risk_v13'
PREVIOUS=ROOT/'function_origin_v12'
DEST=ROOT/'neighborhood_origin_v13'
if DEST.exists():raise FileExistsError('Do not initialize a phase twice')
gate=read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests']!=27:
    raise ValueError('New actual mechanism checks required')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed')
previous=read(PREVIOUS/'FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs']!=32:
    raise ValueError('Actual reviewed V12 required')
if sha(SOURCE/'warm_model.py')!=sha(PREVIOUS/'snapshot/warm_model.py'):
    raise ValueError('Actual ordinary-risk source changed')
session=read(PREVIOUS/'SESSION.json')
for fold,plan in session['plans'].items():
    for key in ('inner','outer','warm_inner','warm_outer','inner_context','outer_context'):
        if sha(plan[key])!=plan[key+'_sha256']:raise ValueError('Lawful prior data/capsule changed')
DEST.mkdir()
for name in ('common.py','launch.py','honest_model.py','warm_model.py','test_warm.py'):
    shutil.copy2(PREVIOUS/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'risk_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_risk.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from risk_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((PREVIOUS/'run_checks.py').read_text(encoding='utf8').replace("('test_warm',)","('test_warm','test_risk')"),encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='risk_t2':
        from risk_model import create as factory
    else:
        raise ValueError('Unknown frozen method')
    return factory(config)
''',encoding='utf8')
worker=(PREVIOUS/'worker.py').read_text(encoding='utf8').replace("job['config']['method']=='warm_t2'", "job['config']['method'] in ('warm_t2','risk_t2')")
(DEST/'worker.py').write_text(worker,encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32),
         dict(id='N_continue',method='warm_t2',kind='continue',max_steps=16),
         dict(id='N_field_expand',method='warm_t2',kind='expand',max_steps=16)]
grammar += [dict(id=name,method='risk_t2',kind=kind,risk=risk,rho=.05,max_steps=16)
            for name,kind,risk in [('S_continue','continue','sam'),('S_field_expand','expand','sam'),
                                    ('E_continue','continue','two_step'),('E_field_expand','expand','two_step')]]
for config in grammar:config['line']='neighborhood_risk'
write(DEST/'GRAMMAR.json',grammar)
controller=(PREVIOUS/'controller.py').read_text(encoding='utf8')
replacements={
    "'warm_model.py','honest_model.py'":"'warm_model.py','honest_model.py','risk_model.py'",
    "INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','N_continue','N_field_expand']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','N_continue','N_field_expand','S_continue','S_field_expand']",
    "'function_preserving'":"'neighborhood_risk'",
    "mechanisms=('continue','expand','hidden_block','forest','both')":"mechanisms=('continue','expand','sam','two_step','forest','both')",
    "config['method']=='warm_t2'":"config['method'] in ('warm_t2','risk_t2')",
    "choice['config']['method']=='warm_t2'":"choice['config']['method'] in ('warm_t2','risk_t2')",
    "('N_continue','N_field_expand','N_hidden_block')":"('N_continue','N_field_expand','S_continue','S_field_expand','E_continue','E_field_expand')",
}
for old,new in replacements.items():
    if old not in controller:raise ValueError('Controller mechanism anchor missing: '+old)
    controller=controller.replace(old,new)
needle="    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,unique_blind_refits=len(checked),"
extra='''    for fold in ('dev0','dev1','dev2'):
        for name in ('N_continue','N_field_expand'):
            now=ROOT/'results'/f'inner_{name}_{fold}'
            prior=ROOT.parent/'function_origin_v12/results'/f'inner_{name}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']):
                raise ValueError('Actual matched ordinary-risk predictions changed')
            if read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps'] or read(now/'CURVES.json')!=read(prior/'CURVES.json'):
                raise ValueError('Actual matched ordinary-risk checkpoint/full curves changed')
'''
if needle not in controller:raise ValueError('Pre-truth control gate anchor missing')
controller=controller.replace(needle,extra+needle)
controller=controller.replace("six_actual_historical_magnitude_controls_exact=True,query_truth_not_opened=True)","six_actual_historical_magnitude_controls_exact=True,six_actual_V12_neural_controls_full_curves_exact=True,query_truth_not_opened=True)")
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',dict(plans=session['plans']))
write(DEST/'CAPSULE_GATE.json',dict(passed=True,actual_previous_capsule_gate=read(PREVIOUS/'CAPSULE_GATE.json'),
      previous_gate_sha256=sha(PREVIOUS/'CAPSULE_GATE.json'),all_plan_data_and_capsule_hashes_rechecked=True,
      no_new_teacher_or_data_derivation=True,capsules_private=True))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\n\nAll six contexts reuse independently verified V12 own-FIT capsules/data without new target reads. Inner actual ordinary controls must reproduce full trajectories before any outer metric truth access. Two additional exposure controls are ordered using the local model\'s own-fold SAM feedback, not external score or outer feedback.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(str(DEST))
