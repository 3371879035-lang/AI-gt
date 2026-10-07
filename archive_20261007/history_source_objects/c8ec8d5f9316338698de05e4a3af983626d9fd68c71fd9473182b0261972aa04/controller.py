"""Finite own-fold feedback exploration; external workloads retain headroom."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import psutil
from common import ROOT,PYTHON,read,write,sha,identity,alive,metric

OLD=ROOT.parents[1]/'aggressive_origin_20261002/joint_kernel_v5'
SOURCES=['common.py','router.py','worker.py','warm_model.py','honest_model.py','factor_model.py','primitives.py','edge_model.py','edge_primitives.py','risk_model.py','risk_primitives.py']
INITIAL=['T_actual_T2', 'T_magnitude_time', 'T_magnitude_dual', 'N_continue', 'N_field_expand', 'N_hidden_block', 'F_full_delta', 'E_piecewise', 'E_cubic', 'E_shared', 'J_affine']


def configs():
    if (ROOT/'SESSION.json').exists():
        return read(ROOT/'SESSION.json')['grammar']
    return read(ROOT/'GRAMMAR.json')


def prepare():
    if (ROOT/'SESSION.json').exists():
        raise FileExistsError('Session already prepared')
    checks=read(ROOT/'TESTS.json')
    if not read(ROOT/'ACTUAL_FIT_GATE.json')['passed']:raise ValueError('Actual parent/schema/exposure gate required')
    if not checks['passed']:
        raise ValueError('Engineering checks required')
    snapshot=ROOT/'snapshot'
    snapshot.mkdir()
    source_hashes={}
    for name in SOURCES:
        shutil.copy2(ROOT/name,snapshot/name)
        source_hashes[name]=sha(snapshot/name)
    old=read(OLD/'SESSION.json');old['plans']=read(ROOT/'DATA_MANIFEST.json')['plans']
    plans={};metric_hashes={}
    for fold,plan in old['plans'].items():
        inner=Path(plan['inner']);outer=Path(plan['outer'])
        if sha(inner)!=plan['inner_sha256'] or sha(outer)!=plan['outer_sha256']:
            raise ValueError('Changed actual historical data')
        data=dict(np.load(outer,allow_pickle=False))
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or set(data['fit_ids'])&set(data['query_ids']):
            raise ValueError('Illegal outer FIT/query')
        for stage in ('inner','outer'):
            if sha(plan['warm_'+stage])!=plan['warm_'+stage+'_sha256'] or sha(plan[stage+'_context'])!=plan[stage+'_context_sha256']:
                raise ValueError('Actual lawful capsule/data binding changed')
        warm=dict(np.load(plan['warm_outer'],allow_pickle=False))
        if set(warm)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or set(warm['fit_ids'])&set(warm['query_ids']):raise ValueError('Warm input is not blind')
        plans[fold]=plan
        metric_hashes[fold]=sha(OLD/'metrics_only'/f'{fold}.npz')
    write(ROOT/'SESSION.json',dict(created=datetime.now().astimezone().isoformat(),sources=source_hashes,
          snapshot=str(snapshot),plans=plans,lineage=old['lineage'],grammar=configs(),initial=INITIAL,
          seed=20261002,outer_score_reward=False,development_folds_reused=True,
          original_confirmation_used=False,finite_grammar=True,noise_floor_calibrated=False,
          metrics_only_sha256=metric_hashes,controller_sha256=sha(Path(__file__)),
          audit_source_sha256=sha(ROOT.parent/'audit_correction_jacobian_v44.py')))


def job(config,fold,stage,fixed=None):
    session=read(ROOT/'SESSION.json');plan=session['plans'][fold]
    jid=f'{stage}_{config["id"]}_{fold}'
    key=('warm_'+stage) if config['method'] in ('warm_t2','factor_adaptation','hidden_edge','correction_risk') else stage
    result=dict(id=jid,config=config,fold=fold,stage=stage,fixed_steps=fixed,seed=session['seed'],
                sources=session['sources'],snapshot=session['snapshot'],data=plan[key],
                data_sha256=plan[key+'_sha256'],out=str(ROOT/'results'/jid))
    if config['method'] in ('warm_t2','factor_adaptation','hidden_edge','correction_risk'):
        result.update(context=plan[stage+'_context'],context_sha256=plan[stage+'_context_sha256'])
    return result


def batch(jobs,tag):
    pending=list(jobs);active={};peak=0;failed=[];start=time.monotonic()
    for item in jobs:
        write(ROOT/'jobs'/(item['id']+'.json'),item)
    while pending or active:
        for name,(process,log,item,ident) in list(active.items()):
            if process.poll() is not None:
                log.close();del active[name]
                if process.returncode:
                    failed.append(name)
                print('finished '+name+' code='+str(process.returncode),flush=True)
        resources=read(ROOT/'SETTINGS.json')
        cpu=psutil.cpu_percent(interval=.5);free=psutil.virtual_memory().available/2**30
        maximum=min(int(resources['max_workers']),(psutil.cpu_count(logical=False) or 4)-4)
        allowed=(pending and cpu<resources['start_below_cpu_percent'] and free>resources['minimum_free_gb'] and len(active)<max(1,maximum))
        if allowed and not (ROOT/'STOP').exists():
            item=pending.pop(0);dest=Path(item['out'])
            if (dest/'RESULT.json').exists():
                continue
            if (dest/'RUN.lock').exists() or (dest/'FAILED.json').exists():
                raise RuntimeError('Recorded job requires review, not duplicate start')
            path=ROOT/'logs'/(item['id']+'.log');path.parent.mkdir(exist_ok=True)
            log=path.open('w',encoding='utf-8')
            process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(Path(item['snapshot'])/'worker.py'),
                                      '--job',str(ROOT/'jobs'/(item['id']+'.json'))],cwd=ROOT,
                                     stdout=log,stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            active[item['id']]=(process,log,item,identity(process.pid))
            peak=max(peak,len(active));print('started '+item['id']+' pid='+str(process.pid),flush=True)
        if (ROOT/'STOP').exists():
            for process,log,item,ident in active.values():
                if alive(ident):
                    process.terminate()
            raise RuntimeError('Own-session STOP')
        write(ROOT/'LIVE.json',dict(stage=tag,running={name:ident for name,(_,_,_,ident) in active.items()},
              queued=len(pending),cpu_percent=cpu,free_gb=free,peak_parallel=peak,
              updated=datetime.now().astimezone().isoformat(),elapsed_seconds=time.monotonic()-start))
        time.sleep(.5)
    if failed:
        raise RuntimeError('Implementation failures require diagnosis: '+str(failed))
    return dict(jobs=len(jobs),peak_parallel=peak,seconds=time.monotonic()-start)


def inner(fold):
    return [read(path) for path in sorted((ROOT/'results').glob(f'inner_*_{fold}/RESULT.json'))]


def vector(config):
    keys=('correction_risk',)
    mechanisms=('continue','expand','hidden_block','forest','both','full_delta','piecewise','cubic','shared','affine','correction_risk')
    return np.array([1.]+[float(config['line']==key) for key in keys]+
                    [float(key in str(config)) for key in mechanisms],float)


def propose(fold, wave):
    records=inner(fold);observed={record['config']['id'] for record in records}
    X=np.stack([vector(record['config']) for record in records])
    strongest_previous=max(record['metrics']['score'] for record in records if record['config']['method'] != 'correction_risk')
    reward=np.array([record['metrics']['score']-strongest_previous for record in records])
    covariance=np.linalg.inv(np.eye(X.shape[1])+X.T@X/.1)
    mean=covariance@X.T@reward/.1
    proposed=[];ranking=[]
    for line in ('correction_risk',):
        unseen=[config for config in configs() if config['line']==line and config['id'] not in observed]
        ranked=[]
        for config in unseen:
            v=vector(config);mu=float(v@mean);uncertainty=float(np.sqrt(v@covariance@v))
            ranked.append(dict(config=config,expected=mu,uncertainty=uncertainty,ucb=mu+uncertainty))
        ranked.sort(key=lambda item:item['ucb'],reverse=True)
        ranking.extend(ranked)
        if ranked:
            proposed.append(ranked[0]['config'])
    program=dict(branch_order=[item['id'] for item in proposed],batch_width=len(proposed),
                 stop_after_feedback_wave=2,protected_budget_one_unseen_branch_per_line=True)
    write(ROOT/'policy'/(fold+'_DECISION_'+str(wave)+'.json'),dict(own_fold=fold,
          actual_source_jobs=[record['id'] for record in records],posterior=mean.tolist(),
          reward_reference='actual strongest own-inner historical magnitude/T2 control',
          initial_same_start_continuation_and_field_expansion_protected=True,finite_grammar_exhaustion_not_learned_stop=True,
          ranking=ranking,program=program,outer_reward_used=False,noise_floor_calibrated=False))
    return proposed


def freeze():
    selected=[]
    for fold in ('dev0','dev1','dev2'):
        records=inner(fold)
        for line,control in [('correction_risk','T_actual_T2')]:
            choices=[record for record in records if record['config']['line']==line]
            winner=max(choices,key=lambda record:record['metrics']['score'])
            parent=next(record for record in choices if record['config']['id']==control)
            previous=max([r for r in choices if r['config']['method'] in ('t2_control','honest_forest')],key=lambda r:r['metrics']['score'])
            roles=[('winner',winner),('control',parent),('previous_winner',previous)]
            for name in ('N_continue', 'N_field_expand', 'N_hidden_block', 'F_full_delta', 'E_piecewise', 'E_cubic', 'E_shared', 'J_affine', 'J_cubic', 'J_shared'):
                roles.append((name,next(r for r in choices if r['config']['id']==name)))
            for role,record in roles:
                selected.append(dict(fold=fold,line=line,role=role,source_job=record['id'],
                                     config=record['config'],steps=record['steps']))
    write(ROOT/'OUTER_FREEZE.json',dict(selected=selected,source_hashes=read(ROOT/'SESSION.json')['sources'],
          graph_and_epoch_frozen_before_outer=True,outer_worker_labels_absent=True))
    return selected


def pre_metric_gate():
    frozen=read(ROOT/'OUTER_FREEZE.json');session=read(ROOT/'SESSION.json')
    for name,digest in session['sources'].items():
        if sha(Path(session['snapshot'])/name)!=digest:raise ValueError('Frozen source changed')
    checked=set()
    for choice in frozen['selected']:
        jid=f'outer_{choice["config"]["id"]}_{choice["fold"]}'
        if jid in checked:continue
        checked.add(jid);out=ROOT/'results'/jid;result=read(out/'RESULT.json')
        plan=session['plans'][choice['fold']]
        data_key='warm_outer' if choice['config']['method'] in ('warm_t2','factor_adaptation','hidden_edge','correction_risk') else 'outer'
        if sha(plan[data_key])!=plan[data_key+'_sha256'] or result['data_sha256']!=plan[data_key+'_sha256']:
            raise ValueError('Outer data identity changed')
        if result['sources']!=frozen['source_hashes'] or result['config']!=choice['config'] or result['steps']!=choice['steps']:
            raise ValueError('Refit differs from own-inner freeze')
        if sha(out/'model.pkl')!=result['model_sha256'] or sha(out/'prediction.npz')!=result['prediction_sha256']:
            raise ValueError('Outer output identity changed')
        data=dict(np.load(plan[data_key],allow_pickle=False));pred=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(data)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or not np.array_equal(pred['query_ids'],data['query_ids']):
            raise ValueError('Blind refit identity/isolation invalid')
        if choice['config']['method'] in ('warm_t2','factor_adaptation','hidden_edge','correction_risk') and sha(plan['outer_context'])!=plan['outer_context_sha256']:
            raise ValueError('Frozen own-FIT capsule changed')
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
        for stage in ('inner','outer'):
            now=ROOT/'results'/f'{stage}_F_full_delta_{fold}'
            prior=ROOT.parent/'factor_origin_v41/results'/f'{stage}_F_full_delta_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:raise ValueError('Actual V41 hidden AdamW prediction/ID/step differs')
            if read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):raise ValueError('Actual V41 complete hidden AdamW trajectory differs')
            historical_ordinary.append(dict(job=now.name,source_job=prior.name,pred_ID_step_fullcurves_events_exact=True))
        for name in ('E_piecewise','E_cubic','E_shared'):
            for stage in ('inner','outer'):
                now=ROOT/'results'/f'{stage}_{name}_{fold}'
                prior=ROOT.parent/'hidden_edge_origin_v43/results'/f'{stage}_{name}_{fold}'
                a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
                if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:raise ValueError('Actual V43 ordinary edge prediction differs')
                if read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):raise ValueError('Actual V43 ordinary full trajectory differs')
                historical_ordinary.append(dict(job=now.name,source_job=prior.name,pred_ID_step_fullcurves_events_exact=True))
        for config in configs():
            if config['method']!='correction_risk':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            curves=read(now/'CURVES.json');events=read(now/'STAGES.json')
            if not events or any(not e['original_base_gradients_absent'] or not e['reference_input_derivative_preserved'] for e in events):raise ValueError('Frozen-gradient/reference input protocol invalid')
            if curves[0]['mean_expert_delta_RMS']!=0 or curves[0]['FIT_correction_Jacobian']['mean_half_squared_norm']>1e-14:raise ValueError('Initial correction/input derivative differs')
            if any(not c['adaptation']['original_parameters_frozen'] for c in curves):raise ValueError('Original tensor changed')
    for path in sorted((ROOT/'results').glob('*/RESULT.json')):
        result=read(path)
        for artifact,key in [('CURVES.json','curves_sha256'),('STAGES.json','stages_sha256')]:
            if sha(path.parent/artifact)!=result[key]:raise ValueError('Curve/state hashes changed')
    write(ROOT/'ORDINARY_TRAJECTORY_GATE.json',dict(passed=True,historical_controls=historical_ordinary,
        same_actual_ordinary_historical_trajectories_exact=True,
        real_FIT_correction_Jacobian_risk_protocol_valid=True,outer_truth_not_opened=True))

    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,unique_blind_refits=len(checked),
          all_sources_data_output_hashes_checked=True,actual_T2_controls_exact=True,
          six_actual_historical_magnitude_controls_exact=True,eighteen_actual_V12_full_trajectories_exact=True,
          actual_FIT_correction_Jacobian_risk_valid=True,eighteen_actual_V43_edge_full_trajectories_exact=True,six_actual_V41_hidden_AdamW_full_trajectories_exact=True,query_truth_not_opened=True))


def review():
    pre_metric_gate()
    frozen=read(ROOT/'OUTER_FREEZE.json');rows=[];control_ok=[]
    for choice in frozen['selected']:
        fold=choice['fold'];jid=f'outer_{choice["config"]["id"]}_{fold}'
        result=read(ROOT/'results'/jid/'RESULT.json')
        if result['sources']!=frozen['source_hashes']:
            raise ValueError('Outer frozen-source mismatch')
        if result['config']!=choice['config'] or result['steps']!=choice['steps']:
            raise ValueError('Outer graph/epoch differs from own-fold freeze')
        prediction=dict(np.load(ROOT/'results'/jid/'prediction.npz',allow_pickle=False))
        metric_path=OLD/'metrics_only'/f'{fold}.npz'
        if sha(metric_path)!=read(ROOT/'SESSION.json')['metrics_only_sha256'][fold]:
            raise ValueError('Metric reference changed after freeze')
        metric_data=dict(np.load(metric_path,allow_pickle=False))
        if not np.array_equal(prediction['query_ids'],metric_data['ids']):
            raise ValueError('Metric/worker row mismatch')
        measured=metric(metric_data['y'],prediction['prediction'])
        parent=metric(metric_data['y'],metric_data['parent'])
        rows.append(dict(**choice,metrics=measured,matched_local_T2=parent,
                         delta_vs_T2=measured['score']-parent['score'],job_id=jid))
        if choice['role']=='control':
            control_ok.append(np.array_equal(prediction['prediction'],metric_data['parent']))
    historical=[]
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
    if len(control_ok)!=3 or not all(control_ok):
        raise ValueError('Actual T2 dual-target mean control failed byte-exact reproduction')
    for row in rows:
        control=next(item for item in rows if item['fold']==row['fold'] and item['line']==row['line'] and item['role']=='control')
        row['delta_vs_same_recipe_control']=row['metrics']['score']-control['metrics']['score']
        previous=next(item for item in rows if item['fold']==row['fold'] and item['role']=='previous_winner')
        row['delta_vs_actual_previous_winner']=row['metrics']['score']-previous['metrics']['score']
    aggregates=[]
    for line in ('correction_risk',):
        winners=[row for row in rows if row['line']==line and row['role']=='winner']
        aggregates.append(dict(line=line,mean_delta_vs_T2=float(np.mean([row['delta_vs_T2'] for row in winners])),
              mean_delta_vs_own_control=float(np.mean([row['delta_vs_same_recipe_control'] for row in winners])),
              fold_deltas_vs_T2=[row['delta_vs_T2'] for row in winners],source_jobs=[row['source_job'] for row in winners],
              mean_delta_vs_actual_previous_winner=float(np.mean([row['delta_vs_actual_previous_winner'] for row in winners])),
              fold_deltas_vs_actual_previous_winner=[row['delta_vs_actual_previous_winner'] for row in winners]))
    write(ROOT/'OUTER_REVIEW.json',dict(status='complete_local_diagnostic',rows=rows,aggregates=aggregates,
          actual_T2_controls_byte_exact=True,reused_development_folds=True,official_score_used=False,
          query_labels_not_used_in_refit=True,original_confirmation_used=False))
    return aggregates


def replay():
    worlds=[]
    for fold in ('dev0','dev1','dev2'):
        records=inner(fold);static=sorted(records,key=lambda record:record['id'])
        learned=[record for record in records if record['config']['id'] in INITIAL]
        for wave in (1,2):
            decision=read(ROOT/'policy'/(fold+'_DECISION_'+str(wave)+'.json'))
            for name in decision['program']['branch_order']:
                learned.extend(record for record in records if record['config']['id']==name)
        def trace(order):
            best=-float('inf');values=[]
            for record in order:
                best=max(best,record['delta_vs_T2']);values.append(dict(job=record['id'],best=best))
            return values
        worlds.append(dict(fold=fold,static=trace(static),learned=trace(learned),
                           views_related=True,only_observed_arms_replayed=True))
    write(ROOT/'POLICY_REPLAY.json',dict(worlds=worlds,unknown_arm_scores_not_fabricated=True,
          used_for_policy_reward=False,not_independent_historical_worlds=True))


def run():
    lock=ROOT/'DRIVER.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',dict(identity=identity(os.getpid()),started=datetime.now().astimezone().isoformat()))
    try:
        session=read(ROOT/'SESSION.json')
        if sha(Path(__file__))!=session['controller_sha256']:
            raise ValueError('Controller changed after freeze')
        grammar={config['id']:config for config in configs()}
        first=batch([job(grammar[name],fold,'inner') for name in INITIAL for fold in session['plans']],'initial_mechanisms')
        feedback_waves=[]
        for wave in (1,2):
            additional=[]
            for fold in session['plans']:
                additional.extend(job(config,fold,'inner') for config in propose(fold,wave))
            feedback_waves.append(batch(additional,'own_fold_feedback_'+str(wave)))
        choices=freeze();replay()
        refs={}
        for choice in choices:
            item=job(choice['config'],choice['fold'],'outer',choice['steps']);refs[item['id']]=item
        third=batch(list(refs.values()),'blind_outer_confirmation')
        aggregates=review()
        write(ROOT/'REPORT.json',dict(status='finite_wave_completed',waves=[first,*feedback_waves,third],
              aggregates=aggregates,new_submission_created=False,local_only=True,
              finished=datetime.now().astimezone().isoformat(),next_step='Codex review actual curves and controls; change failed mechanisms, not seeds'))
        audit_path=ROOT.parent/'audit_correction_jacobian_v44.py'
        if sha(audit_path)!=session['audit_source_sha256']:raise ValueError('Independent audit source changed')
        if any((ROOT/name).exists() for name in ('AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json','AUDIT_LAUNCH.json')):
            raise FileExistsError('Do not repeat independent audit')
        with (ROOT/'audit.log').open('w',encoding='utf8') as out,(ROOT/'audit.stderr').open('w',encoding='utf8') as err:
            audit_process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(audit_path)],cwd=ROOT.parent,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        write(ROOT/'AUDIT_LAUNCH.json',dict(identity=identity(audit_process.pid),
            audit_source_sha256=sha(audit_path),finite_once_after_REPORT=True,not_extra_exploration_training=True))
    except Exception:
        write(ROOT/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc()))
        raise
    finally:
        lock.unlink(missing_ok=True)


def snapshot():
    driver=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(json.dumps(dict(driver_alive=bool(driver and alive(driver['identity'])),
        live=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
        completed_inner=len(list((ROOT/'results').glob('inner_*/RESULT.json'))),
        completed_outer=len(list((ROOT/'results').glob('outer_*/RESULT.json'))),
        failures=[str(path.relative_to(ROOT)) for path in (ROOT/'results').glob('*/FAILED.json')],
        finished=(ROOT/'REPORT.json').exists()),ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','snapshot','review'])
    globals()[parser.parse_args().mode]()
