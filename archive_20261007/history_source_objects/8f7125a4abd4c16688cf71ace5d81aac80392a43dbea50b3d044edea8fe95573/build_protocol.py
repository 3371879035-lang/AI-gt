"""Build the fresh protocol from completed controls, without editing them."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'history_mechanism'
def rep(s,a,b):
    if a not in s:raise ValueError('Missing protocol anchor '+a[:70])
    return s.replace(a,b)
worker=(OLD/'worker.py').read_text(encoding='utf-8')
worker=rep(worker,"fixed=job.get('fixed_steps'),seed=job['seed'])","fixed=job.get('fixed_steps'),seed=job['seed'],fit_ids=data['fit_ids'])")
(ROOT/'worker.py').write_text(worker,encoding='utf-8')
export=(OLD/'full_export.py').read_text(encoding='utf-8')
export=rep(export,"for name in ('rfr_model.py','full_export.py'):","for name in ('rfr_model.py','legacy_rfr.py','full_export.py'):")
export=rep(export,"('rfr_model.py','full_export.py','RECIPE.json','FIT.npz','QUERY.npz')","('rfr_model.py','legacy_rfr.py','full_export.py','RECIPE.json','FIT.npz','QUERY.npz')")
export=rep(export,"fixed=cfg['fixed_layers'],seed=cfg['seed'])","fixed=cfg['fixed_layers'],seed=cfg['seed'],fit_ids=fit['ids'])")
(ROOT/'full_export.py').write_text(export,encoding='utf-8')
metric=(OLD/'metrics.py').read_text(encoding='utf-8')
metric=rep(metric,"!=9 or len(f['selected'])!=9","!=6 or len(f['selected'])!=6")
metric=rep(metric,"Missing complete frozen9 blind refits","Missing complete frozen6 blind refits")
metric=rep(metric,"no_outer_refeedback_to_training=True)","no_outer_refeedback_to_training=True,head_exclusion_not_end_to_end_honesty=True)")
(ROOT/'metrics.py').write_text(metric,encoding='utf-8')
s=(OLD/'controller.py').read_text(encoding='utf-8')
s=rep(s,'max_workers=3','max_workers=1')
s=rep(s,'len(active)<3','len(active)<1')
first=s.index('"""');end=s.index('"""',first+3)+3
s=s[:first]+'"""Finite complementary-head gradient line, with exact actual legacy controls."""'+s[end:]
s=rep(s,"SOURCES=['rfr_model.py','worker.py','full_export.py','metrics.py']","SOURCES=['rfr_model.py','legacy_rfr.py','worker.py','full_export.py','metrics.py']\nLEGACY_PHASE=ROOT.parent/'history_mechanism'")
a=s.index('def grammar():');b=s.index('def history_artifact',a)
s=s[:a]+'''def grammar():
    common=dict(width=64,random_features=128,check_every=1,risk='smooth_absolute',max_layers=64)
    return [dict(common,id='RFR_absolute',mechanism='representation'),
            dict(common,id='RFR_crossfit',mechanism='crossfit_representation')]

'''+s[b:]
s=rep(s,"if read(ROOT/'ACTUAL_FIT_GATE.json')['model_sha256']!=sha(ROOT/'rfr_model.py'):raise ValueError('Changed model after actual FIT gate')","if read(ROOT/'ACTUAL_FIT_GATE.json')['model_sha256']!=sha(ROOT/'rfr_model.py'):raise ValueError('Changed model after actual FIT gate')\n    legacy=read(LEGACY_PHASE/'SESSION.json')\n    if sha(ROOT/'legacy_rfr.py')!=legacy['sources']['rfr_model.py']:raise ValueError('Legacy source drift')\n    if not read(LEGACY_PHASE/'AUDIT_COMPLETED.json')['passed']:raise ValueError('Legacy independent audit incomplete')")
s=rep(s,"deeper_policy=dict(max_layers=128,best_step_at_least=48,late_window=16,all_late_interval_improvements_positive=True,\n                             deterministic_same_start_prefix_rebuild=True,not_state_continuation=True),","legacy_representation_controls={fold:{stage:history_artifact(LEGACY_PHASE/'results'/f'{stage}_RFR_absolute_{fold}') for stage in ('inner','outer')} for fold in plans},\n          head_exclusion_not_end_to_end_honesty=True,no_seed_width_ridge_or_depth_sweep=True,")
start=s.index('def deepen_rule(');end=s.index('def freeze_outer()',start);s=s[:start]+s[end:]
insert=s.index("    write(ROOT/'PRE_METRIC_GATE.json'",s.index('def pre_metric_gate'))
s=s[:insert]+'''    legacy_checks=[]
    for fold,by_stage in s['legacy_representation_controls'].items():
        for stage,ref in by_stage.items():
            new=ROOT/'results'/f'{stage}_RFR_absolute_{fold}';r=read(new/'RESULT.json');oldr=read(ref['result'])
            if sha(ref['result'])!=ref['result_sha256'] or sha(ref['curves'])!=ref['curves_sha256']:raise ValueError('Historical complete prefix changed')
            if r['config']!=oldr['config'] or r['steps']!=oldr['steps'] or read(new/'CURVES.json')!=read(ref['curves']):raise ValueError('Actual legacy full trajectory differs')
            p=dict(np.load(new/'prediction.npz',allow_pickle=False));op=dict(np.load(ref['prediction'],allow_pickle=False))
            if not all(np.array_equal(p[k],op[k]) for k in p):raise ValueError('Actual legacy prediction/IDs differ')
            legacy_checks.append(dict(fold=fold,stage=stage,complete_trajectory_prediction_ID_depth_exact=True,source_job=ref['id'],source_result_sha256=ref['result_sha256']))
'''+s[insert:]
s=rep(s,"query_truth_opened=False,source_and_saved_inference_checked=True","query_truth_opened=False,actual_legacy_full_trajectory_checks=legacy_checks,source_and_saved_inference_checked=True")
start=s.index("        batch([job(cfg,fold,'inner')",s.index('def run():'));end=s.index('        choices=freeze_outer()',start)
s=s[:start]+"        batch([job(cfg,fold,'inner') for fold in s['plans'] for cfg in s['grammar']],'fixed64_inner')\n"+s[end:]
s=rep(s,"inner_jobs=9+len(deeper),outer_jobs=9","inner_jobs=6,outer_jobs=6")
s=rep(s,"inner_completed=9+len(deeper),outer_completed=9","inner_completed=6,outer_completed=6")
(ROOT/'controller.py').write_text(s,encoding='utf-8')
print('Fresh six-inner/six-blind protocol built; no training launched')
