"""Execute frozen numerical learners without changing original model sources."""
from harness import *
import argparse,subprocess,shutil,concurrent.futures,platform,collections
from catalogue import build,PRODUCT
WORKERS=int(os.environ.get('REPRO_WORKERS','3'))
def command(cmd,name,timeout=1800,cwd=None):
    log=ROOT/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
    begin=time.time()
    try:
        with log.open('w',encoding='utf-8') as stream:
            p=subprocess.run(cmd,cwd=cwd or REPO,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout,env=os.environ.copy())
        status=p.returncode
    except Exception:
        log.write_text(traceback.format_exc(),encoding='utf-8');status=-1
    result=dict(name=name,returncode=status,seconds=time.time()-begin,log=str(log.relative_to(ROOT)))
    print(json.dumps(result),flush=True)
    return result

def parallel(cmds):
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(lambda pair:command(pair[0],pair[1]),cmds))
def environment():
    import importlib.metadata
    names=['numpy','pandas','scipy','scikit-learn','torch','catboost','lightgbm','threadpoolctl','pytest','psutil']
    return dict(python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),workers=WORKERS,packages={n:importlib.metadata.version(n) for n in names})
def restore_inputs():
    src=REPO/'work/massdream_rrsi_v2_20260926/submissions/MDV2_TimeResidual_20260926/CANDIDATE.json'
    dest=REPO/'work/massdream_rrsi_v2_20260926/runs/cpu_v2_01/jobs/r02_1_6520a7e7ad0e/result.json'
    restoration=[]
    if not dest.exists():
        write(dest,dict(recipe=read(src)['recipe'],reconstructed_recipe_only=True,source_path=src.relative_to(REPO).as_posix(),source_sha256=digest(src),not_an_original_result=True))
        restoration.append(dict(path=dest.relative_to(REPO).as_posix(),source=str(src.relative_to(REPO)),scope='recipe-only restoration for a new cold-cache contract'))
    for fold in ('dev0','dev1'):
        src=REPO/f'work/agent_dream_20260927_v5/evidence/r21/{fold}/PROTOCOL.json'
        dest=REPO/f'work/structural_dream_20260927_r21_interaction_attention/runs/{fold}/PROTOCOL.json'
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if digest(src)!=digest(dest):raise ValueError('Refuse to replace existing protocol')
        else:shutil.copyfile(src,dest)
        restoration.append(dict(path=dest.relative_to(REPO).as_posix(),source=src.relative_to(REPO).as_posix(),scope='exact archived row contract copied; no original paths rewritten'))
    if not (ROOT/'SOURCE_RESTORATION.json').exists():write(ROOT/'SOURCE_RESTORATION.json',restoration)

def add_dependencies(cat):
    tasks={t['key']:t for t in cat['tasks']};aliases=cat['aliases']
    recipe=read(REPO/'work/massdream_rrsi_v2_20260926/submissions/MDV2_TimeResidual_20260926/CANDIDATE.json')['recipe']
    product=read(REPO/'work/structural_dream_20260927_r03_submission/MANIFEST.json')['recipe']
    def add(label,module,recipe,seed,fold,tr,va,kind='learner',scope='both'):
        t=dict(label=label,module_path=module,source_sha=digest(REPO/module),recipe=recipe,seed=seed,kind=kind,train=tr,valid=va,fold=fold,scope=scope,original_prediction=None,original_status=None,original_result=None)
        t['key']=task_key(t);tasks.setdefault(t['key'],t)
        aliases.append(dict(key=t['key'],stage='baseline_dependency',fold=fold,id=label,kind='reference',scope=scope))
        return t
    for fold in ('dev0','dev1','dev2','confirmation'):
        f=cat['folds'][fold]
        add('V20Y_'+fold,'work/v20y_final_20260926/v20y_model.py',{},260926,fold,f['train'],f['valid'],kind='v20y')
        add('MDV2raw_'+fold,'work/massdream_rrsi_v2_20260926/learners.py',recipe,260926,fold,f['train'],f['valid'],scope='time')
    p=read(REPO/'work/agent_dream_20260927_v2/evidence/r14/size/PROTOCOL.json');f=p['fold']
    for size in ('small','full'):
        tr=f['nested_small_train'] if size=='small' else f['train'];va=f['valid'];fold='sensitivity0_'+size
        cat['folds'][fold]=dict(fold=fold,train=tr,valid=va)
        add('V20Y_'+fold,'work/v20y_final_20260926/v20y_model.py',{},260926,fold,tr,va,kind='v20y')
        add('MDV2raw_'+fold,'work/massdream_rrsi_v2_20260926/learners.py',recipe,260926,fold,tr,va,scope='time')
        for seed in (260927,260928):
            add(f'Product_{fold}_{seed}',PRODUCT,product,seed,fold,tr,va,scope='time')
            add(f'R09_size_{size}_{seed}','work/structural_dream_20260927_r09_verify/neural.py',p['r09'],seed,fold,tr,va,scope='time')
            aliases[-1].update(stage='r14_scale_R09',kind='candidate')
        add(f'R19B_size_{size}','work/structural_dream_20260927_r19b_oof_mix/neural.py',{'mode':'oof_mix'},260927,fold,tr,va,scope='iron')
        aliases[-1].update(stage='r19b_size',kind='candidate')
    cat['tasks']=list(tasks.values());write(ROOT/'CATALOGUE.json',cat)
    for t in cat['tasks']:write(ROOT/'tasks'/(t['key']+'.json'),t)
    return cat

def archives():
    results=[]
    for n in (4,5,6):
        p=REPO/f'work/agent_dream_20260927_v{n}/verify_published.py'
        results.append(command([sys.executable,str(p)],f'archive_v{n}'))
    for n in ('r25','r25b','r26','r27a','r27b'):
        p=REPO/f'work/agent_dream_20260927_v8/evidence/{n}/verify_evidence.py'
        results.append(command([sys.executable,str(p),'verify','--output',str(p.parent)],f'archive_v8_{n}'))
    write(ROOT/'ARCHIVE_SCRIPT_AUDITS.json',results)
    return results

def teacher_caches():
    tp=REPO/'work/agent_dream_20260927_v6/teacher.py';m=load(tp);m.freeze(REPO)
    proto=read(m.home(REPO)/'PROTOCOL.json')
    jobs=[([sys.executable,str(tp),'worker','--repo',str(REPO),'--job',str(m.home(REPO)/'queue'/(j['id']+'.json'))], 'teacher_'+j['id']) for j in proto['jobs']]
    results=parallel(jobs);write(ROOT/'TEACHER_JOBS.json',results)
    if any(r['returncode'] for r in results):raise RuntimeError('Teacher cold fits failed; no guard bypass')
    m.assemble(REPO)
    pp=REPO/'work/agent_dream_20260927_v8/pipeline_oof.py';pm=load(pp);pm.freeze(REPO)
    proto=read(pm.home(REPO)/'PROTOCOL.json')
    jobs=[([sys.executable,str(pp),'worker','--repo',str(REPO),'--job',str(pm.home(REPO)/'queue'/(j['id']+'.json'))], 'pipeline_'+j['id']) for j in proto['jobs']]
    results=parallel(jobs);write(ROOT/'PIPELINE_JOBS.json',results)
    if any(r['returncode'] for r in results):raise RuntimeError('Full pipeline cold fits failed; no guard bypass')
    pm.assemble(REPO)
    write(ROOT/'CACHE_BUILD_SUCCESS.json',dict(teacher_jobs=len(read(m.home(REPO)/'PROTOCOL.json')['jobs']),pipeline_jobs=len(proto['jobs']),pipeline_comparison=read(pm.home(REPO)/'MDV2_COMPARISON.json')))

def execute_tasks(cat,which='all'):
    deferred=lambda t: ('r22_deployment_loss/neural.py' in t['module_path'] or 'joint_residual' in t['module_path'])
    tasks=[t for t in cat['tasks'] if which=='all' or (which=='ordinary' and not deferred(t)) or (which=='dependent' and deferred(t))]
    tasks=sorted(tasks,key=lambda t:(t['module_path']!=PRODUCT,t.get('kind')!='v20y',t['label']))
    if which=='ordinary':
        shard=int(os.environ.get('REPRO_SHARD','0'));shards=int(os.environ.get('REPRO_SHARDS','1'))
        tasks=[t for i,t in enumerate(tasks) if i%shards==shard]
    commands=[([sys.executable,'-X','utf8','-B',str(ROOT/'harness.py'),str(ROOT/'tasks'/(t['key']+'.json'))],t['key']) for t in tasks if not (OUT/t['key']/'result.json').exists()]
    results=parallel(commands);write(ROOT/f'COMMAND_RESULTS_{which}.json',results)
    return results

def finalize(cat):
    rows=[]
    for t in cat['tasks']:
        p=OUT/t['key']/'result.json'
        if not p.exists():rows.append(dict(key=t['key'],label=t['label'],status='not_completed'));continue
        r=read(p);rows.append({k:r[k] for k in ('status','seconds','raw_metrics','historical_comparison','exception_type') if k in r}|dict(key=t['key'],label=t['label'],original_status=t.get('original_status')))
    before=read(ROOT/'FROZEN_INPUTS.json');protected={p:digest(REPO/p) for p in before}
    if protected!=before:raise ValueError('Protected source/input bytes changed')
    summary=dict(unique_tasks=len(cat['tasks']),alias_tasks=len(cat['aliases']),counts=dict(collections.Counter(r['status'] for r in rows)),rows=rows,skipped=cat['skipped'],pointer_unchanged=True,current_best_sha256=digest(REPO/'CURRENT_BEST.json'),environment=environment(),interpretation='Exact recipe/data/seed cold reruns; prediction equality is reported separately. No new official score or submission upload.')
    write(ROOT/'COLD_REPRODUCTION_SUMMARY.json',summary);print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','skipped')}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['all','ordinary','dependent','caches','summarize']);args=parser.parse_args()
    if not (ROOT/'ENVIRONMENT.json').exists():write(ROOT/'ENVIRONMENT.json',environment())
    if not (ROOT/'FROZEN_INPUTS.json').exists():
        paths=[REPO/'CURRENT_BEST.json',REPO/'SUBMISSION_LEDGER.csv']+list((REPO/'work/v20y_final_20260926/data').glob('*.csv'))+list((REPO/'work').glob('**/*.py'))
        write(ROOT/'FROZEN_INPUTS.json',{p.relative_to(REPO).as_posix():digest(p) for p in paths if ROOT not in p.parents})
    restore_inputs()
    cat=add_dependencies(build()) if not (ROOT/'CATALOGUE.json').exists() else read(ROOT/'CATALOGUE.json')
    if args.action=='summarize':finalize(cat);return
    if args.action in ('all','ordinary'):archives();execute_tasks(cat,'ordinary')
    if args.action in ('all','caches'):
        try:teacher_caches()
        except Exception:write(ROOT/'CACHE_BUILD_FAILURE.json',dict(error=traceback.format_exc()))
    if args.action in ('all','dependent'):execute_tasks(cat,'dependent')
    finalize(cat)
if __name__=='__main__':main()
