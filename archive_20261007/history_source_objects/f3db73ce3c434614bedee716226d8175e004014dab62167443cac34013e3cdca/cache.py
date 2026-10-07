"""Build nested, episode-query-excluding memory teachers for reused outer FITs."""
import argparse,os,shutil,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.model_selection import KFold
from common import ROOT,read,write,sha,disjoint
from resource_runner import batch,identity,alive,load_prediction

HISTORY=ROOT.parent.parent/'self_dream_t2_validation_20261001'
V1=ROOT.parent/'verification_v1'

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable episode teacher cache')
    old=read(HISTORY/'SESSION.json');oldjobs=read(V1/'FROZEN_JOBS.json');folds=[];jobs=[]
    for i,f in enumerate(old['folds']):
        fold=f['fold'];template=next(j for j in old['teacher_jobs'] if j['id']==f'{fold}_outer_teacher_query')
        if sha(template['data'])!=template['data_sha256']:raise ValueError('Audited outer FIT source changed')
        with np.load(template['data'],allow_pickle=False) as z:x,y,ids,names=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','names')]
        base=next(j for j in oldjobs if j['fold']==fold and j['role']=='coherent_1')
        if sha(base['data'])!=base['data_sha256']:raise ValueError('Audited blind refit source changed')
        with np.load(base['data'],allow_pickle=False) as z:
            if 'query_y' in z or not np.array_equal(z['fit_ids'],ids):raise ValueError('FIT identity or query label violation')
            qids=z['query_ids'].copy()
        disjoint(ids,qids);episodes=[]
        for e,(support,query) in enumerate(KFold(3,shuffle=True,random_state=13001+i).split(ids)):
            cached=HISTORY/'teachers'/f'{fold}_outer_teacher_oof{e}';r=read(cached/'RESULT.json')
            if r['query_targets_present'] or not r['exact_model_replay'] or sha(cached/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Cached episode teacher invalid')
            z=load_prediction(cached)
            if not np.array_equal(z['query_ids'],ids[query]) or not np.array_equal(z['fit_ids'],ids[support]):raise ValueError('Episode teacher split mismatch')
            disjoint(ids[support],ids[query]);disjoint(ids[support],qids);traces=[]
            for k,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=22001+10*i+e).split(support)):
                tr=support[tr];va=support[va];disjoint(ids[tr],ids[query]);disjoint(ids[va],ids[query]);disjoint(ids[tr],ids[va])
                jid=f'{fold}_episode{e}_memory_oof{k}';inp=ROOT/'data'/f'{jid}.npz';inp.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(inp,fit_x=x[tr],fit_y=y[tr],fit_ids=ids[tr],query_x=x[va],query_ids=ids[va],names=names)
                jobs.append(dict(template,id=jid,data=str(inp),data_sha256=sha(inp),out=str(ROOT/'teachers'/jid)))
                traces.append({'job_id':jid,'fit_ids':ids[tr].tolist(),'query_ids':ids[va].tolist(),'fit_rows':len(tr)})
            episodes.append({'episode':e,'support_ids':ids[support].tolist(),'query_ids':ids[query].tolist(),
                'query_teacher':str(cached),'query_teacher_sha256':r['prediction_sha256'],'traces':traces})
        folds.append({'fold':fold,'base_data':base['data'],'base_sha256':base['data_sha256'],'episodes':episodes})
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,snap/n)
    for j in jobs:j['sources']=sources
    write(ROOT/'SESSION.json',{'folds':folds,'teacher_jobs':jobs,'sources':sources,'seed':20261001,
        'old_outer_teacher_source_sha256':sha(HISTORY/'SESSION.json'),'no_outer_truth_read':True,
        'official_training_source_hashes':read(V1/'SESSION.json')['official_training_source_hashes'],
        'original_confirmation_not_opened':True,'all_nested_episode_queries_excluded_from_every_memory_teacher_FIT':True})
    print('Prepared 27 new nested memory teachers; 9 lawful existing query teachers reused',flush=True)

def assemble(s):
    outputs=[]
    for f in s['folds']:
        if sha(f['base_data'])!=f['base_sha256']:raise ValueError('Matched FIT source changed')
        with np.load(f['base_data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        if 'query_y' in d:raise ValueError('Outer labels forbidden')
        ids=d['fit_ids'];lookup={i:k for k,i in enumerate(ids)};outer=d['query_ids'];d['episode_count']=np.array(3)
        for ep in f['episodes']:
            e=ep['episode'];cached=Path(ep['query_teacher'])
            if sha(cached/'prediction.npz')!=ep['query_teacher_sha256']:raise ValueError('Cached query teacher changed')
            q=load_prediction(cached);qrows=np.array([lookup[i] for i in ep['query_ids']]);mids=np.array(ep['support_ids']);mrows=np.array([lookup[i] for i in mids]);mlookup={i:k for k,i in enumerate(mids)}
            disjoint(mids,q['query_ids']);disjoint(q['query_ids'],outer)
            parent=np.full(len(mids),np.nan);parts=np.full((len(mids),8),np.nan);sizes=np.empty(len(mids));covered=set()
            for t in ep['traces']:
                disjoint(t['fit_ids'],ep['query_ids']);disjoint(t['query_ids'],ep['query_ids']);disjoint(t['fit_ids'],outer);disjoint(t['fit_ids'],t['query_ids'])
                z=load_prediction(ROOT/'teachers'/t['job_id']);rows=np.array([mlookup[i] for i in z['query_ids']])
                if z['fit_ids'].tolist()!=t['fit_ids'] or z['query_ids'].tolist()!=t['query_ids'] or covered.intersection(rows.tolist()):raise ValueError('Nested teacher mapping/coverage')
                covered.update(rows.tolist());parent[rows]=z['prediction'][:,1];parts[rows]=z['functions'];sizes[rows]=t['fit_rows']
            if covered!=set(range(len(mids))) or not np.isfinite(parent).all():raise ValueError('Nested memory OOF incomplete')
            for prefix,arrays in [('query',(d['fit_x'][qrows],d['fit_y'][qrows],q['prediction'][:,1],q['functions'],ids[qrows],np.full(len(qrows),len(mids)))),
                                  ('memory',(d['fit_x'][mrows],d['fit_y'][mrows],parent,parts,mids,sizes))]:
                for key,a in zip(('x','y','parent','parts','ids','sizes'),arrays):d[f'e{e}_{prefix}_{key}']=a
        dest=ROOT/'data'/f"{f['fold']}_nested_blind.npz";np.savez_compressed(dest,**d)
        outputs.append({'fold':f['fold'],'data':str(dest),'data_sha256':sha(dest),'base_sha256':f['base_sha256'],
            'episode_count':3,'nested_teacher_count':9,'episode_teacher_queries_excluded':True,'outer_query_labels_absent':True})
    write(ROOT/'READY.json',{'status':'NESTED_OUTER_FIT_MEMORY_TEACHERS_READY','folds':outputs,'source_manifest_sha256':sha(ROOT/'SESSION.json'),
        'new_teachers':27,'query_teachers_reused':9,'outer_labels_used':False,'original_confirmation_not_opened':True})

def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',{'identity':identity(os.getpid()),'started_at':datetime.now().astimezone().isoformat()})
    try:
        s=read(ROOT/'SESSION.json')
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Frozen cache source changed')
        write(ROOT/'PHASE.json',{'phase':'nested_outer_FIT_memory_teacher_fits','jobs':len(s['teacher_jobs'])});evidence=batch(s['teacher_jobs'])
        if any(not (Path(j['out'])/'RESULT.json').exists() for j in s['teacher_jobs']):raise RuntimeError('Incomplete new teacher cache')
        assemble(s);write(ROOT/'BATCH_RUNTIME.json',evidence);write(ROOT/'PHASE.json',{'phase':'nested_teacher_cache_complete'})
    except Exception:write(ROOT/'FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)

def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps({'time':datetime.now().astimezone().isoformat(),'driver':d,'driver_alive':bool(d and alive(d['identity'])),
        'phase':read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else None,'live':read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
        'completed':len(list((ROOT/'teachers').glob('*/RESULT.json'))),'failures':[str(p) for p in (ROOT/'teachers').glob('*/FAILED.json')],
        'driver_failure':read(ROOT/'FAILED.json') if (ROOT/'FAILED.json').exists() else None,'ready':read(ROOT/'READY.json') if (ROOT/'READY.json').exists() else None},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.mode]()
