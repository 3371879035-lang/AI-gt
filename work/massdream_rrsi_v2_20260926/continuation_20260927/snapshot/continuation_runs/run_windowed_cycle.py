"""Measured correction to the replay coverage bug; numerical learners unchanged."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,sys,copy,time,argparse
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/massdream_rrsi_v2_20260926';sys.path.insert(0,str(HERE))
import engine_calibration as engine
import run as legacy
from evaluation.windowed_replay import build_windows,replay_pool
from resume_search_driver import usable_result,calibration_spec,pooled_result
from calibration_experiment import evaluate as component_evaluate,recovered_tasks,read,write,sha
from full_teacher_round import evaluate as full_evaluate
from isolated_execution import run_jobs
OUT=ROOT/'continuation_runs';DEST=OUT/'windowed_cycle'


def prepare():
    if (DEST/'PROTOCOL.json').exists():raise FileExistsError('Already frozen')
    history=read(OUT/'redream_after_execution/DEVELOPMENT_HISTORY.json')
    new={r['id'] for r in read(OUT/'recursive_round/RESULTS.json')}
    pop=read(OUT/'redream_after_execution/POPULATION.json')
    old=read(OUT/'redream_after_execution/REPLAY.json')
    old_visits={e['node_id'] for r in old for e in r['events']}
    windows=build_windows(history);t0=time.perf_counter()
    replay=[replay_pool(p,windows,12) for p in pop]
    visits={i for r in replay for i in r['visited_node_ids']}
    behavior={tuple((w['window_id'],tuple(e['node_id'] for e in w['events'])) for w in r['windows']) for r in replay}
    selected=engine.select_jobs(pop,history,4,count=6,replay_results=replay)
    jobs=[]
    for p in selected:
        j=copy.deepcopy(p);j['id']='window_'+p['fingerprint'][:14];j['seed']=260927;j['status']='queued';jobs.append(j)
    source=legacy.source_hashes();legacy.archive_source(DEST,source)
    write(DEST/'WINDOWS.json',windows);write(DEST/'REPLAY.json',replay);write(DEST/'JOBS.json',jobs)
    proto={'source_hashes':source,'window_module_sha256':sha(HERE/'evaluation/windowed_replay.py'),'driver_sha256':sha(__file__),
           'population_sha256':sha(OUT/'redream_after_execution/POPULATION.json'), 'same_population_as_previous_redream':True,
           'windows':len(windows),'policies':len(pop),'policy_window_evaluations':len(windows)*len(pop),
           'budget_per_window':12,'window_budget_unit':'recipe count, not CPU seconds','equal_weight_windows':True,
           'unique_history_records_visited':len(visits),'new_record_ids':sorted(new),
           'new_records_visited_before':sorted(old_visits & new),'new_records_visited_after':sorted(visits & new),
           'distinct_replay_behaviors':len(behavior),'replay_seconds':time.perf_counter()-t0,
           'policy_recipe_ids_before':[j['program_id'] for j in read(OUT/'redream_after_execution/NEXT_JOBS_UNEXECUTED.json')],
           'policy_recipe_ids_after':[j['program_id'] for j in jobs],
           'actual_candidate_requests':len(jobs),'candidate_fold_evaluations':3*len(jobs),
           'confirmation_information_used':False,'independent_external_worlds':False,
           'code_change':'Replace globally budget-starved replay by every recorded stage window with past-only context; numerical learner code unchanged.',
           'champion_sha256':sha(ROOT/'CURRENT_BEST.json')}
    write(DEST/'PROTOCOL.json',proto)
    print('WINDOWED_REPLAY', {k:v for k,v in proto.items() if k not in ('source_hashes','new_record_ids','policy_recipe_ids_before','policy_recipe_ids_after')},flush=True)


def worker(ident):
    proto=read(DEST/'PROTOCOL.json')
    if legacy.source_hashes()!=proto['source_hashes']:raise ValueError('Frozen numerical code changed')
    j=next(j for j in read(DEST/'JOBS.json') if j['id']==ident)
    if j['recipe']['family']=='teacher_calibration':
        s=calibration_spec(j['recipe'],ident);fun=full_evaluate if s['teacher_kind']=='v20y_full' else component_evaluate
        for f in ('dev0','dev1','dev2'):
            if not usable_result(fun(s,f)):raise RuntimeError('Correction failed')
        r={**j,**pooled_result(s),'id':ident,'parent_id':j.get('parent_id'),'lineage_id':j.get('lineage_id',ident),'depth':j.get('depth',0)}
    else:r=legacy.fit_job(j,recovered_tasks()[:3],DEST,proto['source_hashes'])
    r['replay_window']='windowed_followup';r['split_role']='development';write(DEST/'complete'/f'{ident}.json',r)
    if not usable_result(r):raise SystemExit(2)


def execute():
    jobs=read(DEST/'JOBS.json');pending=[{'id':j['id'],'argv':[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--id',j['id']]} for j in jobs if not (DEST/'complete'/f"{j['id']}.json").exists()]
    if pending:
        n=1
        while (DEST/f'execution_{n}').exists():n+=1
        run_jobs(pending,HERE,DEST/f'execution_{n}',max_workers=2,timeout_seconds=600)
    results=[read(DEST/'complete'/f"{j['id']}.json") if (DEST/'complete'/f"{j['id']}.json").exists() else {**j,'status':'unknown_unfinished','outcome':None} for j in jobs]
    write(DEST/'RESULTS.json',results)
    if sha(ROOT/'CURRENT_BEST.json')!=read(DEST/'PROTOCOL.json')['champion_sha256']:raise RuntimeError('Official pointer changed')
    print('WINDOWED_REAL_RESULTS',[(r['id'],r['status'],r.get('outcome')) for r in results],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['prepare','execute','worker']);p.add_argument('--id');a=p.parse_args()
    if a.cmd=='worker':worker(a.id)
    else:globals()[a.cmd]()
