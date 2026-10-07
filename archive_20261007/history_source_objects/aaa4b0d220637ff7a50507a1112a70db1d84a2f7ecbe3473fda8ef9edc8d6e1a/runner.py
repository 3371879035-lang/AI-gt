"""Bounded CPU executor. Scientific proposals come from Codex after feedback."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parent
PYTHON=Path(r'D:\python\python.exe')
def now(): return datetime.now(timezone.utc)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,default=None):
    try:return json.loads(Path(p).read_text('utf-8'))
    except FileNotFoundError:return default
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def log(event,**v):
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'time':now().isoformat(),'event':event,**v},ensure_ascii=False)+'\n')

def prerequisites_ready(job):
    dependency=job.get('parent_preparation_job')
    if not dependency:return True
    if Path(dependency).name!=dependency:raise ValueError('Invalid parent preparation identity')
    done=read(ROOT/'artifacts'/dependency/'DONE.json',{})
    return done.get('status')=='completed' and done.get('historical_confirmation_preparation_only') is True
def alive(identity):
    if not identity:return False
    try:
        p=psutil.Process(identity['pid'])
        return abs(p.create_time()-identity['create_time'])<.5 and p.exe().lower()==str(PYTHON).lower() and identity['marker'] in ' '.join(p.cmdline())
    except (psutil.Error,KeyError):return False
def deadline_requires_stop(settings,active_count,manual_stop=False,at=None):
    if manual_stop:return True
    reached=(at or now())>=datetime.fromisoformat(settings['stop_at'])
    return reached and not (settings.get('finish_active_after_checkpoint',False) and active_count>0)
def snapshot():
    jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    states={j['job_id']:read(ROOT/'status'/f"{j['job_id']}.json",{'status':'queued'}) for j in jobs}
    reviewed=read(ROOT/'SUPERVISOR_STATE.json',{}).get('reviewed_jobs',[])
    result={'time':now().isoformat(),'daemon_alive':alive(read(ROOT/'daemon.json',{})),
        'counts':{s:sum(v['status']==s for v in states.values()) for s in ('queued','running','completed','failed','cancelled')},
        'new_terminal_jobs':[k for k,v in states.items() if v['status'] in ('completed','failed') and k not in reviewed],
        'running':[{'job_id':k,**v,'process_alive':alive(v)} for k,v in states.items() if v['status']=='running'],
        'memory_available_gb':round(psutil.virtual_memory().available/2**30,2),'settings':read(ROOT/'SETTINGS.json'),
        'closed':(ROOT/'CLOSED.json').exists()}
    save(ROOT/'SNAPSHOT.json',result);return result
def queue(path):
    settings=read(ROOT/'SETTINGS.json')
    if now()>=datetime.fromisoformat(settings['no_new_training_after']) or (ROOT/'STOP').exists():raise RuntimeError('New training closed')
    proposal=read(path);files={'worker.py','joint_pc.py','density_models.py'}
    families={exp['config']['family'] for exp in proposal['experiments']}
    if 'factor_pc' in families:files.add('factor_pc.py')
    if 'tensor_interaction' in families:files.add('tensor_models.py')
    if 'teacher_energy' in families:files.add('teacher_energy.py')
    if 'reliable_energy' in families:files.update({'teacher_energy.py','reliable_energy.py'})
    if 'frozen_energy' in families:files.update({'teacher_energy.py','reliable_energy.py','frozen_energy.py'})
    if 'rational' in families:files.add('rational_models.py')
    if 'orthogonal_residual' in families:files.add('orthogonal_residual.py')
    if 'kernel_residual' in families:files.update({'kernel_residual.py','orthogonal_residual.py'})
    if 'denoised_anchor_pc' in families:files.add('denoised_anchor_pc.py')
    if 'joint_factor_residual' in families:files.update({'joint_factor_residual.py','kernel_residual.py','orthogonal_residual.py'})
    if 'center_scale_residual' in families:files.add('center_scale_residual.py')
    if 'crossfit_sensitivity' in families:files.add('crossfit_sensitivity.py')
    if 'direct_spline_factors' in families:files.add('direct_spline_factors.py')
    if 'joint_density_coding' in families:files.add('joint_density_coding.py')
    if 'unrolled_target_pc' in families:files.add('unrolled_target_pc.py')
    if 'ordinal_residual_distribution' in families:files.add('ordinal_residual_distribution.py')
    if 'expert_target_pc' in families:files.update({'expert_target_pc.py','unrolled_target_pc.py'})
    if 'warm_channel_coupling' in families:files.update({'warm_channel_coupling.py','parent_engine/w07/source/distribution.py'})
    if 'functional_mixture_lad' in families:files.add('functional_mixture_lad.py')
    if 'trajectory_energy_pc' in families:files.update({'trajectory_energy_pc.py','expert_target_pc.py','unrolled_target_pc.py'})
    if 'warm_tangent_lad' in families:files.update({'warm_tangent_lad.py','warm_channel_coupling.py','parent_engine/w07/source/distribution.py'})
    if any(e.get('parent_preparation_job') for e in proposal['experiments']):files.update({'nested_w07_worker.py','runner.py'})
    if 'w07_nested_parent' in families or 'nested_functional_features' in families:
        files.update({'nested_w07_worker.py','baseline_protocol.py','runner.py'})
        files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'parent_engine').rglob('*') if p.suffix in ('.py','.json'))
    if 'nested_functional_features' in families:files.add('expert_contrast_features.py')
    if any(e['config'].get('capacity_matching') for e in proposal['experiments']):files.add('capacity_matched_features.py')
    hashes={n:sha(ROOT/n) for n in sorted(files)}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,h in hashes.items():
        (source/name).parent.mkdir(parents=True,exist_ok=True)
        if not (source/name).exists():shutil.copyfile(ROOT/name,source/name)
        if sha(source/name)!=h:raise ValueError('Frozen source changed')
    dataset=ROOT/'data/dataset.npz';protocol=ROOT/'data/protocol.json';created=[]
    for exp in proposal['experiments']:
        folds=[]
        for fold in exp.get('folds',['dev0','dev1','dev2']):
            if exp.get('parent_preparation_job'):
                prep=read(ROOT/'jobs'/(exp['parent_preparation_job']+'.json'))
                if not prep or prep.get('kind')!='matched_confirmation_preparation' or prep['folds'][0]['id']!=fold:raise ValueError('Wrong pending parent contract')
                if prep['dataset_hash']!=sha(dataset) or prep['protocol_hash']!=sha(protocol):raise ValueError('Pending data contract differs')
                recipe=read(ROOT/'parent_engine/w07/W07_RECIPE.json')
                # The prediction hashes are bound and audited before any fitting,
                # after the explicitly named preparation job completes.
                import baseline_protocol
                folds.append({'id':fold,'parent_recipe_hash':baseline_protocol.recipe_hash('w07b'),'pending_parent_preparation':exp['parent_preparation_job']})
                continue
            if exp.get('kind')=='matched_confirmation_preparation':
                if read(protocol)['splits'].get(fold,{}).get('role')!='confirmation':raise ValueError('Expected declared historical confirmation partition')
                folds.append({'id':fold,'parent_recipe_hash':'matched_confirmation_preparation_not_performance'})
                continue
            parent_dir=ROOT/exp.get('parent_bundle_directory','data/parents')
            if not parent_dir.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Parent must be isolated inside research root')
            pp=parent_dir/fold/'predictions.npz';mp=pp.with_name('metadata.json');m=read(mp)
            if m['prediction_sha256']!=sha(pp) or m['contract']['dataset_sha256']!=sha(dataset) or m['contract']['protocol_sha256']!=sha(protocol):raise ValueError('Parent/data/protocol changed')
            folds.append({'id':fold,'parent_path':str(pp),'parent_hash':sha(pp),'metadata_path':str(mp),'metadata_hash':sha(mp),'parent_recipe_hash':m['parent_recipe_hash']})
            if exp.get('warm_initial_directory'):
                wp=ROOT/exp['warm_initial_directory']/fold/'manifest.json'
                if not wp.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Warm manifest outside isolation')
                warm=read(wp)
                for stage in ('selection','refit'):
                    entry=warm[stage]
                    for pk,hk in [('checkpoint_path','checkpoint_sha256'),('metadata_path','metadata_sha256')]:
                        p=Path(entry[pk])
                        if not p.resolve().is_relative_to(ROOT.resolve()) or sha(p)!=entry[hk]:raise ValueError('Warm initial artifact mismatch')
                folds[-1].update(warm_manifest_path=str(wp),warm_manifest_sha256=sha(wp))
            if exp.get('feature_bundle_directory'):
                fd=ROOT/exp['feature_bundle_directory']/fold
                if not fd.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Functional features must be isolated')
                fp,fm=fd/'features.npz',fd/'metadata.json';meta=read(fm)
                if sha(fp)!=meta['feature_sha256'] or meta['parent_prediction_sha256']!=sha(pp) or meta['parent_recipe_hash']!=m['parent_recipe_hash']:raise ValueError('Functional feature source mismatch')
                folds[-1].update(feature_path=str(fp),feature_hash=sha(fp),feature_metadata_path=str(fm),feature_metadata_hash=sha(fm))
        for seed in exp['seeds']:
            jid=f"{exp['experiment_id']}__{seed}";dest=ROOT/'jobs'/f'{jid}.json'
            record={**exp,'job_id':jid,'root':str(ROOT),'seed':int(seed),'folds':folds,'source_dir':str(source),'source_files':hashes,'source_hash':digest,
                'dataset_hash':sha(dataset),'protocol_hash':sha(protocol),'parent_recipe_hash':folds[0]['parent_recipe_hash'],
                'created_at':now().isoformat(),'proposal':str(Path(path).resolve()),'recipe_hash':hashlib.sha256(json.dumps(exp['config'],sort_keys=True).encode()).hexdigest()}
            if dest.exists():
                old=read(dest)
                if any(old[k]!=record[k] for k in ('config','source_hash','seed','parent_recipe_hash','dataset_hash','protocol_hash')):raise ValueError('Existing job cannot be overwritten')
            else:save(dest,record);created.append(jid)
    log('queued',proposal=str(path),jobs=created);return {'queued':created,'source_hash':digest}
def resources(active):
    cpu=psutil.cpu_count() or 1;free=psutil.virtual_memory().available/2**30;rss=[]
    for st in active.values():
        if alive(st):
            try:rss.append(psutil.Process(st['pid']).memory_info().rss/2**30)
            except psutil.Error:pass
    estimate=max(1.3,max(rss,default=0)*1.5)
    reserve=float(read(ROOT/'SETTINGS.json').get('reserve_ram_gb',5.))
    memslots=max(0,int((free+sum(rss)-reserve)//estimate))
    external=max(0.,psutil.cpu_percent(interval=.2)/100*cpu-len(active))
    slots=min(cpu-2,memslots,max(1,int(cpu-external-2)))
    return {'slots':max(0,slots),'free_gb':free,'worker_estimate_gb':estimate,'logical_cpus':cpu,'estimated_external_cpu_cores':external}
def daemon():
    for name in ('jobs','status','logs','results','artifacts'):(ROOT/name).mkdir(exist_ok=True)
    if alive(read(ROOT/'daemon.json',{})):raise RuntimeError('Live daemon already owns queue')
    lock=ROOT/'daemon.lock'
    if lock.exists():
        if alive(read(lock,{})):raise RuntimeError('Live daemon holds lock')
        lock.unlink()
    me={'pid':os.getpid(),'create_time':psutil.Process().create_time(),'marker':str(ROOT/'runner.py'),'started_at':now().isoformat()}
    with lock.open('x',encoding='utf-8') as f:json.dump(me,f)
    save(ROOT/'daemon.json',me);log('daemon_started',**me);active={}
    try:
        # Adopt owned live workers, including interrupted daemon launches.
        for proc in psutil.process_iter(['pid','exe','cmdline','create_time']):
            try:
                cmd=proc.info['cmdline'] or []
                if str(proc.info['exe']).lower()!=str(PYTHON).lower() or '--job' not in cmd:continue
                jp=Path(cmd[cmd.index('--job')+1]).resolve()
                if jp.parent!=(ROOT/'jobs').resolve() or not jp.exists():continue
                st={'status':'running','pid':proc.pid,'create_time':proc.info['create_time'],'marker':str(jp),'recovered':True}
                active[jp.stem]=st;save(ROOT/'status'/jp.name,st)
            except (psutil.Error,ValueError,IndexError):pass
        for p in (ROOT/'status').glob('*.json'):
            st=read(p)
            if st['status']=='running' and p.stem not in active:
                done=read(ROOT/'artifacts'/p.stem/'DONE.json')
                save(p,{**st,'status':'completed' if done else 'failed','reason':'recovered exited worker'})
        while True:
            settings=read(ROOT/'SETTINGS.json')
            for jid,st in list(active.items()):
                if alive(st):continue
                done=read(ROOT/'artifacts'/jid/'DONE.json')
                save(ROOT/'status'/f'{jid}.json',{**st,'status':'completed' if done else 'failed','finished_at':now().isoformat()})
                log('job_finished',job_id=jid,status='completed' if done else 'failed');del active[jid]
            if deadline_requires_stop(settings,len(active),(ROOT/'STOP').exists()):
                for jid,st in active.items():
                    if alive(st):psutil.Process(st['pid']).terminate()
                    save(ROOT/'status'/f'{jid}.json',{**st,'status':'cancelled','reason':'authorized deadline'})
                for p in (ROOT/'jobs').glob('*.json'):
                    if not (ROOT/'status'/p.name).exists():save(ROOT/'status'/p.name,{'status':'cancelled','reason':'authorized deadline before start'})
                save(ROOT/'CLOSED.json',{'time':now().isoformat(),'reason':'authorized deadline','official_best_is_archived_only':96.513})
                log('session_closed');break
            budget=resources(active);save(ROOT/'RESOURCE_STATE.json',budget)
            if now()<datetime.fromisoformat(settings['no_new_training_after']) and budget['free_gb']>float(settings.get('reserve_ram_gb',5.))+.5:
                jobs=[p for p in (ROOT/'jobs').glob('*.json') if not (ROOT/'status'/p.name).exists()]
                jobs=[p for p in jobs if prerequisites_ready(read(p))]
                policy=read(ROOT/'deployed_policy.json',{})
                # Ranking only uses already-observed history and proposal fields.
                if jobs and policy:
                    try:
                        import exploration
                        history=[read(p) for p in (ROOT/'results').glob('*.json')]
                        jobs=exploration.rank_pending(jobs,policy,history) if hasattr(exploration,'rank_pending') else jobs
                    except Exception as e:log('policy_rank_error',error=str(e))
                jobs=sorted(jobs,key=lambda p:(read(p).get('priority',1),p.name)) if not policy else jobs
                for p in jobs:
                    if len(active)>=budget['slots'] or psutil.virtual_memory().available/2**30<float(settings.get('reserve_ram_gb',5.))+.5:break
                    job=read(p);cmd=[str(PYTHON),'-X','utf8','-B',str(Path(job['source_dir'])/'worker.py'),'--job',str(p)]
                    env=os.environ.copy();env['PYTHONHASHSEED']='0'
                    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[name]='1'
                    with (ROOT/'logs'/f'{p.stem}.log').open('ab') as out:
                        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                    st={'status':'running','pid':child.pid,'create_time':psutil.Process(child.pid).create_time(),'marker':str(p),'started_at':now().isoformat()}
                    save(ROOT/'status'/p.name,st);active[p.stem]=st;log('job_started',job_id=p.stem,pid=child.pid);time.sleep(2)
            snapshot();time.sleep(15)
    finally:
        snapshot()
        if read(lock,{}).get('pid')==os.getpid():lock.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['snapshot','queue','daemon']);p.add_argument('--proposal');a=p.parse_args()
    if a.command=='snapshot':print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
    elif a.command=='queue':print(json.dumps(queue(a.proposal),ensure_ascii=False,indent=2))
    else:daemon()
