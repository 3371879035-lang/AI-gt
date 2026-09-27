"""Independent scalar score, provenance and replay verification; no model fitting.

Run from an extracted full research package. JSON contains both scientific
limits and measured checks; this is not an independent human code review.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,math,collections,time
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'continuation_runs';HERE=ROOT/'work/massdream_rrsi_v2_20260926';CHAMP=ROOT/'work/v20y_final_20260926'
sys.path[:0]=[str(HERE),str(CHAMP)]
from core import ALL_FEATURES
from evaluation.windowed_replay import stamp


def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    started=time.perf_counter();samples=pd.read_csv(CHAMP/'data/train_samples.csv');features=pd.read_csv(CHAMP/'data/train_features.csv')
    assert samples.sample_id.is_unique and features.sample_id.is_unique
    d=samples.merge(features,on='sample_id',how='left',validate='one_to_one',sort=False)
    assert d.sample_id.tolist()==samples.sample_id.tolist()
    y=d[['tap_iron','tap_time_len']].to_numpy(float);x=d[ALL_FEATURES].to_numpy(float)
    tasks=read(HERE/'runs/cpu_v2_01/PROTOCOL.json')['fold_tasks'];task_by={t['fold']:t for t in tasks};baselines={}
    for t in tasks:
        p=HERE/'runs/cpu_v2_01/baseline'/f"{t['fold']}.npz";meta=read(p.with_suffix('.json'));a=np.load(p)
        assert digest(p)==meta['prediction_sha256'] and digest(p.with_suffix('.joblib'))==meta['model_sha256']
        assert a['train'].tolist()==t['train'] and a['valid'].tolist()==t['valid']
        assert not set(t['train'])&set(t['valid']);baselines[t['fold']]=a['pred']
    errors=[];scalar_checks=0;fold_checks=0;reload_checks=0;reload_max=0.;teacher_trace_checks=0
    def metrics(truth,pred):
        assert truth.shape==pred.shape and np.isfinite(pred).all() and (pred>0).all()
        w=[math.fsum(abs(float(a)-float(b)) for a,b in zip(truth[:,j],pred[:,j]))/math.fsum(float(a) for a in truth[:,j]) for j in range(2)]
        return w,100-50*sum(w)
    def check_metric(truth,base,pred,row,which=''):
        nonlocal scalar_checks
        w,sc=metrics(truth,pred);bw,_=metrics(truth,base);g=[50*(bw[j]-w[j]) for j in range(2)]
        actual=row[which+'outcome'];expected={'delta_iron':g[0],'delta_time':g[1],'delta_score':sum(g)}
        for key in expected:errors.append(abs(expected[key]-actual[key]));scalar_checks+=1
        scores=row.get(which+'metrics',{})
        for key,value in [('score',sc),('wmape_iron',w[0]),('wmape_time',w[1])]:
            if key in scores:errors.append(abs(scores[key]-value));scalar_checks+=1
    calibrations=[];neural_diagnostics=0
    for p in sorted((OUT/'jobs').glob('*/*/RESULT.json')):
        r=read(p);assert r['status']=='completed',str(p)
        t=task_by[r['fold']];va=np.array(t['valid']);tr=np.array(t['train']);a=np.load(p.parent/'predictions.npz')
        assert a['valid'].tolist()==t['valid']==r['valid'] and r['train']==t['train']
        assert digest(p.parent/'predictions.npz')==r['prediction_sha256']
        check_metric(y[va],baselines[r['fold']],a['pred'],r);check_metric(y[va],baselines[r['fold']],a['raw'],r,'raw_');fold_checks+=1
        model=p.parent/'correction.joblib'
        if model.exists():
            m=joblib.load(model);pred=m.predict(x[va],a['teacher']);diff=float(np.max(abs(pred-a['raw'])));reload_max=max(reload_max,diff);assert diff<1e-8
            # Identity of query IDs cannot affect this array-only correction API.
            single=m.predict(x[va[:1]],a['teacher'][:1]);assert np.max(abs(single-pred[:1]))<1e-8
            reload_checks+=1;calibrations.append(str(model.relative_to(ROOT)))
        else:neural_diagnostics+=1
    legacy_jobs=[];legacy_counts=collections.Counter();inner_component_fit_counts=0;generic_teacher_fits=0
    for stage in ('recursive_round','windowed_cycle'):
        results=read(OUT/stage/'RESULTS.json')
        for r in results:
            assert r['status']=='completed';legacy_counts[r['recipe']['family']]+=3
            if r['recipe']['family']=='teacher_calibration':continue
            location=OUT/stage/'jobs'/r['id'];yy=[];bb=[];pp=[];raws=[]
            for f in r['folds']:
                name=f['fold'];p=location/f'{name}.npz';a=np.load(p);t=task_by[name];va=np.array(t['valid'])
                assert digest(p)==r['prediction_hashes'][p.name] and a['valid'].tolist()==t['valid']
                check_metric(y[va],baselines[name],a['pred'],f);check_metric(y[va],baselines[name],a['raw'],f,'raw_');fold_checks+=1
                yy.append(y[va]);bb.append(baselines[name]);pp.append(a['pred']);raws.append(a['raw'])
                meta=f['learner'];inner_component_fit_counts+=meta.get('teacher_component_fit_count',0)
                if meta.get('teacher_kind')=='spline':generic_teacher_fits+=meta.get('teacher_fit_count',0)
                for z in meta.get('teacher_oof_trace',[]):assert z['overlap']==0
            check_metric(np.concatenate(yy),np.concatenate(bb),np.concatenate(pp),r);check_metric(np.concatenate(yy),np.concatenate(bb),np.concatenate(raws),r,'raw_')
            legacy_jobs.append(r['id'])
    full_fits=0;component_fits=0;shared_teacher_fits=0
    for dirname in ('teacher_cache','full_teacher_cache'):
        for p in sorted((OUT/dirname).glob('*/CACHE.json')):
            c=read(p);a=np.load(p.parent/'predictions.npz');contract=c['contract'];tr=set(contract['train']);va=set(contract['valid']);covered=[]
            assert not tr&va and digest(p.parent/'predictions.npz')==c['prediction_sha256']
            assert a['train'].tolist()==contract['train'] and a['valid'].tolist()==contract['valid']
            for trace in c['trace']:
                if trace.get('kind')=='full_fit_query':continue
                fit=set(trace['train_ids']);hold=set(trace['valid_ids']);assert not fit&hold and fit|hold==tr and not (fit|hold)&va
                covered+=trace['valid_ids'];teacher_trace_checks+=1
            assert sorted(covered)==sorted(tr)
            if dirname=='full_teacher_cache':
                full_fits+=c['new_full_pipeline_fits'];assert np.array_equal(a['query'],baselines[contract['fold']])
            else:
                component_fits+=c['component_fits'];shared_teacher_fits+=c['teacher_fits']
                from evaluation.trusted_component_loader import load_component_teacher
                m=load_component_teacher(p.parent/'teacher.joblib',c['teacher_sha256']);p2=m.predict(x[a['valid']]);assert np.max(abs(p2-a['query']))<1e-8
    # Frozen numerical sources have not changed during the real searches.
    for stage in ('recursive_round','windowed_cycle'):
        pr=read(OUT/stage/'PROTOCOL.json')
        for relative,sha in pr['source_hashes'].items():assert digest(ROOT/relative)==sha,(stage,relative)
    assert digest(ROOT/'CURRENT_BEST.json')==read(OUT/'recursive_round/PROTOCOL.json')['champion_pointer_sha256']
    controllers=read(OUT/'recursive_round/CONTROLLERS.json');assert set(map(len,controllers.values()))=={6}
    assert len({i for ids in controllers.values() for i in ids})==16
    executions=[]
    for p in sorted(OUT.rglob('EXECUTION.json')):
        # Only real panels/cycles here; watchdog unit-test jobs live outside OUT.
        e=read(p);assert e['peak_workers']<=2 and all(j['status']=='completed' for j in e['jobs']),str(p)
        executions.append({'path':str(p.relative_to(ROOT)),'jobs':len(e['jobs']),'peak_workers':e['peak_workers'],'wall_seconds':e['wall_seconds']})
    windows=read(OUT/'windowed_cycle/WINDOWS.json');win={w['window_id']:w for w in windows};h={n['id']:n for w in windows for n in w['nodes']}
    assert len(h)==sum(len(w['nodes']) for w in windows)
    for w in windows:
        assert all(stamp(n['completed_at'])<=w['start'] for n in w['initial_context'])
        assert not any(n.get('split_role')=='confirmation' for n in w['nodes'])
    temporal_links=0;all_seen=set();replayed=read(OUT/'windowed_cycle/REPLAY.json')
    for r in replayed:
        assert r['proposal_outcome'] is None and r['unknown_proposal_reward'] is None
        for rw in r['windows']:
            w=win[rw['window_id']];seen=set(rw['initial_observation_ids']);last=w['start']
            for e in rw['events']:
                n=h[e['node_id']];assert e['launched_at']>=last and e['launched_at']>=stamp(n['started_at']) and e['revealed_at']>=stamp(n['completed_at'])
                assert not n.get('parent_id') or n['parent_id'] in seen
                assert e['outcome']==n['outcome'];seen.add(e['node_id']);all_seen.add(e['node_id']);last=e['revealed_at'];temporal_links+=1
    new={r['id'] for r in read(OUT/'recursive_round/RESULTS.json')}
    assert new<=all_seen
    assert max(errors,default=0)<1e-9
    frozen=read(OUT/'confirmation/FROZEN.json');conf=read(OUT/'confirmation/RESULTS.json')
    assert all(stamp(r['started_at'])>=stamp(frozen['frozen_at']) for r in conf)
    assert read(OUT/'redream_after_execution/SUMMARY.json')['confirmation_records_consumed']==0
    report={'passed':True,'seconds':time.perf_counter()-started,'fold_prediction_pairs_checked':fold_checks,'scalar_checks':scalar_checks,
            'max_scalar_error':max(errors,default=0),'calibration_model_reload_checks':reload_checks,'max_calibration_reload_error':reload_max,
            'neural_diagnostic_weight_files_saved':False,'neural_diagnostic_fold_evaluations':neural_diagnostics,
            'teacher_inner_row_trace_checks':teacher_trace_checks,'new_shared_component_teacher_fits':shared_teacher_fits,
            'new_shared_teacher_scalar_component_fits':component_fits,'new_full_V20Y_inner_pipeline_fits':full_fits,
            'reused_V20Y_outer_fold_models':len(tasks),'legacy_recipe_jobs':len(legacy_jobs),'search_family_fold_counts':dict(legacy_counts),
            'legacy_internal_teacher_scalar_component_fits':inner_component_fit_counts,'legacy_generic_spline_teacher_fits':generic_teacher_fits,
            'executions':executions,'windowed_replay_event_checks':temporal_links,'windowed_unique_records_seen':len(all_seen),
            'new_search_records_covered':len(new),'official_pointer_unchanged':True,'external_human_review':False,'cross_machine_CI':False,
            'limitations':['Same historical dataset and reused outer confirmation, not independent external validation.',
                'Six recipe requests per controller, not equal CPU time or equal primitive model fits.',
                'Windowed follow-up lacks its own matched baseline; no search-superiority claim.',
                'Current LLM supplied proposal batches. Typed variants are not separate LLM calls.',
                'Neural weight states not saved by historical adapter; predictions, source, recipe and seeds are saved.']}
    write(OUT/'VERIFICATION.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
