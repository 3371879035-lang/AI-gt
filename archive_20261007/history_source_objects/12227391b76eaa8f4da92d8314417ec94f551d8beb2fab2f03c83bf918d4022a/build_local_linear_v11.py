"""Freeze matched constant/local-slope forest origins after real source checks."""
import importlib.util
import shutil
import sys
from common import ROOT,read,write,sha

SOURCE=ROOT/'local_linear_forest_v11'
OLD=ROOT/'tensor_origin_v7'
DEST=ROOT/'local_linear_origin_v11'
if DEST.exists():raise FileExistsError('Never reinitialize a prepared phase')
gate=read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests']<14:
    raise ValueError('Actual independent engineering checks required')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Checked source changed: '+name)
previous=read(ROOT/'oblique_origin_v10/FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs']!=44:
    raise ValueError('Actual complete reviewed V10 required')
sys.path.insert(0,str(SOURCE))
spec=importlib.util.spec_from_file_location('checked_local_forest_source',SOURCE/'model.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
new=module.recommended_configs()
expected={'L_direct_L2','L_time_mean','L_time_linear_L2','L_time_smooth','L_dual_smooth'}
if {c['id'] for c in new}!=expected:raise ValueError('Expected five fixed structural recipes')
DEST.mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
if sha(DEST/'honest_model.py')!=sha(SOURCE/'honest_model.py'):
    raise ValueError('Historical honest grow-tree/control source differs')
shutil.copy2(SOURCE/'model.py',DEST/'llf_model.py')
shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_llf.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from llf_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_tensor',)","('test_llf',)"),encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    else:
        from llf_model import create as factory
    return factory(config)
''',encoding='utf8')
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+new
for config in grammar:config['line']='local_linear_forest'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
changes={
"SOURCES=['common.py','router.py','worker.py','tensor_model.py','honest_model.py']":"SOURCES=['common.py','router.py','worker.py','llf_model.py','honest_model.py']",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','T_CP_direct','T_TT_direct']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','L_time_mean','L_time_linear_L2','L_direct_L2']",
"mechanisms=('cp','tt','direct','residual','forest','both')":"mechanisms=('direct','residual','constant','linear','l2','smooth_l1','both')",
"'functional_tensor'":"'local_linear_forest'",
"('T_CP_direct','T_TT_direct','T_CP_residual','T_TT_residual')":"('L_direct_L2','L_time_mean','L_time_linear_L2','L_time_smooth','L_dual_smooth')",
"initial_direct_origins_protected=True":"initial_direct_origin_and_paired_constant_linear_controls_protected=True",
}
for before,after in changes.items():
    if before not in controller:raise ValueError('Missing controller anchor: '+before)
    controller=controller.replace(before,after)
# All completed artifacts and actual historical controls are checked before
# metric-only truth is opened. Model workers themselves never have those fields.
anchor="def review():\n    frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[]"
insert='''def pre_metric_gate():
    frozen=read(ROOT/'OUTER_FREEZE.json');session=read(ROOT/'SESSION.json')
    for name,digest in session['sources'].items():
        if sha(Path(session['snapshot'])/name)!=digest:raise ValueError('Frozen source changed')
    checked=set()
    for choice in frozen['selected']:
        jid=f'outer_{choice["config"]["id"]}_{choice["fold"]}'
        if jid in checked:continue
        checked.add(jid);out=ROOT/'results'/jid;result=read(out/'RESULT.json')
        plan=session['plans'][choice['fold']]
        if sha(plan['outer'])!=plan['outer_sha256'] or result['data_sha256']!=plan['outer_sha256']:
            raise ValueError('Outer data identity changed')
        if result['sources']!=frozen['source_hashes'] or result['config']!=choice['config'] or result['steps']!=choice['steps']:
            raise ValueError('Refit differs from own-inner freeze')
        if sha(out/'model.pkl')!=result['model_sha256'] or sha(out/'prediction.npz')!=result['prediction_sha256']:
            raise ValueError('Outer output identity changed')
        data=dict(np.load(plan['outer'],allow_pickle=False));pred=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or not np.array_equal(pred['query_ids'],data['query_ids']):
            raise ValueError('Blind refit identity/isolation invalid')
        if not result['save_load_exact'] or not result['outer_query_labels_physically_absent']:
            raise ValueError('Worker isolation/save-load invalid')
        if choice['config']['method']=='t2_control' and not np.array_equal(pred['prediction'],data['query_x'][:,22:]):
            raise ValueError('Actual T2 query control failed before truth access')
    for fold in ('dev0','dev1','dev2'):
        for current,old in [('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]:
            now=ROOT/'results'/f'inner_{current}_{fold}'
            prior=ROOT.parent/'score_supervision_v6/results'/f'inner_{old}_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:
                raise ValueError('Actual strong historical control changed')
    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,unique_blind_refits=len(checked),
          all_sources_data_output_hashes_checked=True,actual_T2_controls_exact=True,
          six_actual_historical_magnitude_controls_exact=True,query_truth_not_opened=True))


def review():
    pre_metric_gate()
    frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[]'''
if anchor not in controller:raise ValueError('Missing independent pre-truth gate anchor')
controller=controller.replace(anchor,insert)
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'DATA_MANIFEST.json',read(OLD/'DATA_MANIFEST.json'))
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\n\nInitial protected exposure covers actual strong controls, mean/slopes with identical honest kernels, and independent direct origin. The remaining smooth-L1 Time and dual branches are ordered sequentially by own-fold actual-feedback Bayesian updates. Eight finite arms, related observed-history replay, fixed grammar exhaustion and uncalibrated noise floor are explicit limitations. All completed artifacts and actual controls pass a pre-metric gate before outer truth is opened. C063 source remains unavailable; no local-versus-official comparison or candidate promotion is inferred.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(str(DEST))
