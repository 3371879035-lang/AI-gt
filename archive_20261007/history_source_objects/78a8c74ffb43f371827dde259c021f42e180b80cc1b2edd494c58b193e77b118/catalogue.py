"""Inventory actual post-cutoff frozen learner jobs, without selecting by score."""
from harness import *
from datetime import datetime
import re,collections
CUTOFF=datetime.fromisoformat('2026-09-27T05:00:00+00:00')
PRODUCT='work/structural_dream_20260927_r03_confirm/distribution.py'
def relpath(s):
    s=str(s).replace('\\','/')
    if '/work/' in s:s='work/'+s.split('/work/',1)[1]
    return s

def build():
    tasks={};aliases=[];skipped=[];folds={}
    for path in sorted((REPO/'work').rglob('BATCH.json')):
        if '/source/' in path.as_posix() or '/source_snapshot/' in path.as_posix():continue
        pp=path.with_name('PROTOCOL.json')
        if not pp.exists():continue
        b=read(path);p=read(pp);f=p.get('fold')
        if not isinstance(f,dict) or 'train' not in f or 'valid' not in f:continue
        ts=b.get('frozen_at',p.get('created_at'))
        if not ts or datetime.fromisoformat(ts.replace('Z','+00:00'))<CUTOFF:continue
        cmds=b.get('scheduler_jobs',[])
        if not cmds:continue
        source_research=relpath(cmds[0]['command'][1]);stage=Path(source_research).parent
        fold=f.get('fold',path.parent.name);folds.setdefault(fold,f)
        feedback=read(path.parent/'FEEDBACK.json') if (path.parent/'FEEDBACK.json').exists() else {}
        deferred=set(feedback.get('deferred_job_ids',[]))
        if 'r20_mechanisms' in str(stage):deferred.add('inverse_posterior_median')
        for job in b.get('jobs',[]):
            if job.get('id') in deferred:
                skipped.append(dict(stage=str(stage),id=job['id'],reason='historically_deferred_not_a_reproduction'));continue
            module=PRODUCT if job['module']=='champion_expert' else (stage/(job['module']+'.py')).as_posix()
            mp=REPO/module
            if not mp.exists():skipped.append(dict(stage=str(stage),id=job['id'],reason='missing_learner_source',path=module));continue
            orig=path.parent/'jobs'/job['id']/'prediction.npz'
            rec=path.parent/'jobs'/job['id']/'result.json'
            expected=read(rec) if rec.exists() else None
            tsj=job.get('frozen_at',ts)
            t=dict(label=stage.name+'__'+fold+'__'+job['id'],module_path=module,source_sha=digest(mp),recipe=job['recipe'],seed=job['seed'],kind='learner',train=f['train'],valid=f['valid'],fold=fold,scope=job['recipe'].get('target_scope','time'),timestamp=tsj,
              original_prediction=orig.relative_to(REPO).as_posix() if orig.exists() else None,
              original_status=expected.get('status') if expected else None,
              original_result=rec.relative_to(REPO).as_posix() if rec.exists() else None,
              recorded_hash=job.get('source_hashes',{}).get(module),
              batch_path=path.relative_to(REPO).as_posix(),protocol_path=pp.relative_to(REPO).as_posix())
            if t['recorded_hash'] and t['source_sha']!=t['recorded_hash']:
                skipped.append(dict(stage=str(stage),id=job['id'],reason='source_hash_mismatch',actual=t['source_sha'],expected=t['recorded_hash']));continue
            validate_split(t['train'],t['valid'],2754);t['key']=task_key(t)
            aliases.append(dict(key=t['key'],stage=stage.name,fold=fold,id=job['id'],kind=job.get('kind','candidate'),scope=t['scope'],batch_path=t['batch_path'],expected_result=t['original_result'],expected_prediction=t['original_prediction']))
            tasks.setdefault(t['key'],t)
    for specpath in sorted((REPO/'work/agent_dream_20260927_v8').glob('*_SPEC.json')):
        spec=read(specpath)
        if spec['id']=='r25':
            skipped.append(dict(stage='v8_r25',reason='recorded_pre-repair_engineering_failures; repaired r25b is replayed'));continue
        for j in spec['jobs']:
            f=folds[j['fold']];module=relpath(j['module_path']);mp=REPO/module
            recipe=dict(j['recipe'])
            if 'repo' in recipe:recipe['repo']=str(REPO)
            orig=REPO/'work/agent_dream_20260927_v8/evidence'/spec['id']/'predictions'/(j['id']+'.npz')
            t=dict(label='v8_'+spec['id']+'__'+j['id'],module_path=module,source_sha=digest(mp),recipe=recipe,seed=j['seed'],kind='learner',train=f['train'],valid=f['valid'],fold=j['fold'],scope=j['deployment'],timestamp=spec.get('created_at'),original_prediction=orig.relative_to(REPO).as_posix() if orig.exists() else None,original_status='completed',original_result=None)
            t['key']=task_key(t);tasks.setdefault(t['key'],t)
            aliases.append(dict(key=t['key'],stage='v8_'+spec['id'],fold=j['fold'],id=j['id'],kind='candidate',scope=t['scope'],expected_prediction=t['original_prediction']))
    output=dict(source_commit='33b22b95d0b790ad8ba1c8948809cadc032d69d8',cutoff='2026-09-27T13:00:00+08:00',tasks=list(tasks.values()),aliases=aliases,skipped=skipped,folds=folds)
    write(ROOT/'CATALOGUE.json',output)
    for t in tasks.values():write(ROOT/'tasks'/(t['key']+'.json'),t)
    print('unique tasks',len(tasks),'aliases',len(aliases),'skipped',len(skipped),'folds',list(folds))
    print('by stage',dict(collections.Counter(a['stage'] for a in aliases)))
    print('SKIPPED',skipped)
    return output
if __name__=='__main__':build()
