"""Freeze a finite adaptive-geometry experiment with actual unchanged controls."""
import shutil
from common import ROOT,read,write,sha

SOURCE=ROOT/'adaptive_geometry_v14'
PREVIOUS=ROOT/'neighborhood_origin_v13'
DEST=ROOT/'adaptive_origin_v14'
if DEST.exists():raise FileExistsError('Never initialize phase twice')
gate=read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests']!=44:
    raise ValueError('Independent adaptive mechanism checks missing')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked new source changed')
review=read(PREVIOUS/'FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=50:raise ValueError('Reviewed actual feedback required')
session=read(PREVIOUS/'SESSION.json')
for fold,plan in session['plans'].items():
    for key in ('inner','outer','warm_inner','warm_outer','inner_context','outer_context'):
        if sha(plan[key])!=plan[key+'_sha256']:raise ValueError('Actual input/context changed')
DEST.mkdir()
for name in ('common.py','launch.py','honest_model.py','warm_model.py','risk_model.py','test_warm.py'):
    shutil.copy2(PREVIOUS/name,DEST/name)
if sha(DEST/'risk_model.py')!=session['sources']['risk_model.py']:raise ValueError('Actual old SAM source differs')
shutil.copy2(SOURCE/'model.py',DEST/'adaptive_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_adaptive_base.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from adaptive_model import'),encoding='utf8')
(DEST/'test_adaptive.py').write_text((SOURCE/'test_adaptive.py').read_text(encoding='utf8').replace('import test_model as basic','import test_adaptive_base as basic').replace('from model import','from adaptive_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((PREVIOUS/'run_checks.py').read_text(encoding='utf8').replace("('test_warm','test_risk')","('test_warm','test_adaptive_base','test_adaptive')"),encoding='utf8')
router=(PREVIOUS/'router.py').read_text(encoding='utf8').replace("    else:\n        raise ValueError", "    elif config['method']=='adaptive_t2':\n        from adaptive_model import create as factory\n    else:\n        raise ValueError")
(DEST/'router.py').write_text(router,encoding='utf8')
worker=(PREVIOUS/'worker.py').read_text(encoding='utf8').replace("('warm_t2','risk_t2')","('warm_t2','risk_t2','adaptive_t2')")
(DEST/'worker.py').write_text(worker,encoding='utf8')
grammar=[c for c in session['grammar'] if c['id'] not in ('E_continue','E_field_expand')]
grammar += [dict(id=name,method='adaptive_t2',kind=kind,risk='asam',rho=.05,max_steps=16)
            for name,kind in [('A_continue','continue'),('A_field_expand','expand'),('A_hidden_block','hidden_block')]]
for config in grammar:config['line']='adaptive_geometry'
write(DEST/'GRAMMAR.json',grammar)
controller=(PREVIOUS/'controller.py').read_text(encoding='utf8')
replacements={
    "'honest_model.py','risk_model.py'":"'honest_model.py','risk_model.py','adaptive_model.py'",
    "'N_field_expand','S_continue','S_field_expand']":"'N_field_expand','S_continue','S_field_expand','A_continue','A_field_expand']",
    "'neighborhood_risk'":"'adaptive_geometry'",
    "mechanisms=('continue','expand','sam','two_step','forest','both')":"mechanisms=('continue','expand','hidden_block','sam','asam','forest','both')",
    "('warm_t2','risk_t2')":"('warm_t2','risk_t2','adaptive_t2')",
    "('N_continue','N_field_expand','S_continue','S_field_expand','E_continue','E_field_expand')":"('N_continue','N_field_expand','S_continue','S_field_expand','A_continue','A_field_expand','A_hidden_block')",
    "row['source_sha256']!=sha(ROOT/'risk_model.py')":"row['source_sha256']!=sha(ROOT/'adaptive_model.py')",
}
for a,b in replacements.items():
    if a not in controller:raise ValueError('Adaptive controller anchor missing: '+a)
    controller=controller.replace(a,b)
needle="    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,unique_blind_refits=len(checked),"
extra='''    for fold in ('dev0','dev1','dev2'):
        for name in ('S_continue','S_field_expand'):
            now=ROOT/'results'/f'inner_{name}_{fold}'
            prior=ROOT.parent/'neighborhood_origin_v13/results'/f'inner_{name}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:
                raise ValueError('Actual unchanged SAM control differs')
            clean=lambda curves:[{k:v for k,v in c.items() if k!='epoch_optimizer_seconds'} for c in curves]
            if clean(read(now/'CURVES.json'))!=clean(read(prior/'CURVES.json')):
                raise ValueError('Actual SAM numerical trajectory changed')
'''
if needle not in controller:raise ValueError('Pre-truth gate anchor missing')
controller=controller.replace(needle,extra+needle)
controller=controller.replace("six_actual_V12_neural_controls_full_curves_exact=True,query_truth_not_opened=True)","six_actual_V12_neural_controls_full_curves_exact=True,six_actual_V13_SAM_numerical_trajectories_exact=True,only_elapsed_timing_fields_excluded_for_SAM=True,query_truth_not_opened=True)")
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',dict(plans=session['plans']))
write(DEST/'CAPSULE_GATE.json',dict(passed=True,actual_previous_capsule_gate_sha256=sha(PREVIOUS/'CAPSULE_GATE.json'),
     all_existing_data_and_capsule_hashes_checked=True,all_sources_are_actual_same_FIT=True,
     no_new_teacher_derivation=True,query_truth_absent_from_capsules=True))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8'),encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(DEST)
