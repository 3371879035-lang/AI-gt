"""Bounded, dynamically parallel T2 residual research; no background automation."""
from pathlib import Path
import os,sys,time,subprocess,shutil,argparse
import numpy as np
import psutil
from sklearn.model_selection import KFold
from common import ROOT,read,write,sha,disjoint

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Session already prepared')
    previous=ROOT.parent/'self_dream_v2_20261001';old=read(previous/'SESSION.json')
    source=ROOT.parent/'context_dream_20261001'/'data'
    with np.load(source/'dataset.npz',allow_pickle=False) as z:
        x,y,ids,names=[z[k].copy() for k in ('X','y','ids','names')]
    if sha(source/'dataset.npz')!=old['dataset_sha256']:raise ValueError('Official dataset identity')
    cp=ROOT.parent/'overnight_20260930'/'canonical_parent.py'
    contract={str(cp):sha(cp),str(cp.with_name('legacy_parent_protocol.py')):sha(cp.with_name('legacy_parent_protocol.py'))}
    manifest=cp.parent/'canonical_source'/'SOURCE_MANIFEST.json'
    contract[str(manifest)]=sha(manifest)
    for p,h in read(manifest).items():
        name=manifest.parent/p
        if sha(name)!=h:raise ValueError('Historical T2 source contract')
        contract[str(name)]=h
    teacherjobs=[];folds=[]
    for i,f in enumerate(old['folds']):
        with np.load(f['search_data'],allow_pickle=False) as z:fit_ids,query_ids=z['fit_ids'].copy(),z['query_ids'].copy()
        lookup={sid:j for j,sid in enumerate(ids)};a=np.array([lookup[s] for s in fit_ids]);b=np.array([lookup[s] for s in query_ids])
        disjoint(a,b);splits=[('query',a,b)]
        for k,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=13001+i).split(a)):splits.append((f'oof{k}',a[tr],a[va]))
        records=[]
        for role,tr,va in splits:
            jid=f"{f['fold']}_teacher_{role}";inp=ROOT/'data'/f'{jid}.npz';inp.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(inp,fit_x=x[tr],fit_y=y[tr],fit_ids=ids[tr],query_x=x[va],query_ids=ids[va],names=names)
            job={'id':jid,'data':str(inp),'data_sha256':sha(inp),'out':str(ROOT/'teachers'/jid),
                'script':'teacher_worker.py','canonical_parent':str(cp),'source_contract':contract,
                'official_source_hashes':old['official_training_source_hashes']}
            teacherjobs.append(job);records.append({'role':role,'job_id':jid,'fit_ids':ids[tr].tolist(),'query_ids':ids[va].tolist()})
        # Residual workers receive only this nested split, not original B/outer.
        dst=ROOT/'data'/f"{f['fold']}_search.npz";shutil.copy2(f['search_data'],dst)
        folds.append({'fold':f['fold'],'search_data':str(dst),'search_sha256':sha(dst),'teacher_traces':records,
            'inner_fit_rows':len(a),'inner_query_rows':len(b),'legacy_world':str(previous/'controllers'/f"{f['fold']}_TREE.json")})
    sources={p.name:sha(p) for p in ROOT.glob('*.py')}
    frozen=ROOT/'snapshots/frozen';frozen.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,frozen/n)
    write(ROOT/'SESSION.json',{'status':'PREPARED','sources':sources,'folds':folds,'teacher_jobs':teacherjobs,
        'official_training_source_hashes':old['official_training_source_hashes'],'dataset_sha256':old['dataset_sha256'],
        'local_only':True,'outer_and_confirmation_not_opened':True,'no_external_weights_or_data':True,
        'canonical_archived_hyperparameters_are_historically_reused':True,
        'hypothesis':'Learn from cross-fitted T2 expert-error contrasts, not replace T2 with an inferior whole-target model',
        'finite_rounds':3,'max_steps':300,'random_seed':20261001})
    print('Prepared 12 cold FIT-only teacher fits, threefold OOF plus held-out query per development fold',flush=True)

def batch(jobs):
    active={};queue=[];peak=0;start=time.monotonic()
    for j in jobs:
        path=ROOT/'jobs'/f"{j['id']}.json"
        if path.exists():
            if read(path)!=j:raise ValueError('Immutable job changed')
        else:write(path,j)
        out=Path(j['out'])
        if (out/'FAILED.json').exists():raise RuntimeError('Failed job must be repaired with a new identity')
        if not (out/'RESULT.json').exists():queue.append((j,path))
    try:
        while queue or active:
            for n,(p,h) in list(active.items()):
                if p.poll() is not None:
                    h.close();del active[n]
                    if p.returncode:raise RuntimeError('Worker failed: '+n)
                    print('completed '+n,flush=True)
            if time.monotonic()-start>3600 or (ROOT/'STOP').exists():raise TimeoutError('Finite execution limit')
            free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2)
            if queue and free>5.0 and cpu<88 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)-2):
                j,path=queue.pop(0);log=ROOT/'logs'/f"{j['id']}.log";log.parent.mkdir(parents=True,exist_ok=True)
                h=log.open('w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(ROOT/'snapshots/frozen'/j['script']),'--job',str(path)],
                   stdout=h,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                active[j['id']]=(p,h);peak=max(peak,len(active));print(f"started {j['id']} pid={p.pid} freeGB={free:.2f}",flush=True)
            write(ROOT/'LIVE.json',{'running':{n:p.pid for n,(p,_) in active.items()},'queued':len(queue),
                'available_gb':free,'cpu_percent':cpu,'peak_parallel':peak,'elapsed_seconds':time.monotonic()-start})
            time.sleep(.5)
        return {'peak_parallel':peak,'jobs':len(jobs),'seconds':time.monotonic()-start}
    finally:
        for p,h in active.values():
            if p.poll() is None:p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
            h.close()

def assemble_teachers(session):
    for f in session['folds']:
        with np.load(f['search_data'],allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
        fitids=data['fit_ids'];idx={sid:i for i,sid in enumerate(fitids)};oof=np.full(len(fitids),np.nan);bank=np.full((len(fitids),8),np.nan);covered=set()
        for trace in f['teacher_traces']:
            path=ROOT/'teachers'/trace['job_id'];r=read(path/'RESULT.json')
            if r['query_targets_present'] or not r['exact_model_replay'] or sha(path/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Teacher evidence invalid')
            disjoint(trace['fit_ids'],trace['query_ids'])
            with np.load(path/'prediction.npz',allow_pickle=False) as z:p,parts,qids=z['prediction'].copy(),z['functions'].copy(),z['query_ids'].copy()
            if qids.tolist()!=trace['query_ids']:raise ValueError('Teacher row alignment')
            if trace['role']=='query':
                if not np.array_equal(qids,data['query_ids']):raise ValueError('Search query lineage')
                data.update(query_parent=p[:,1],query_parts=parts)
            else:
                rows=np.array([idx[s] for s in qids])
                if covered.intersection(rows.tolist()):raise ValueError('Duplicate OOF target')
                covered.update(rows.tolist());oof[rows]=p[:,1];bank[rows]=parts
        if covered!=set(range(len(fitids))) or not np.isfinite(oof).all():raise ValueError('Incomplete lawful OOF')
        data.update(fit_parent=oof,fit_parts=bank)
        path=ROOT/'data'/f"{f['fold']}_residual.npz";np.savez_compressed(path,**data)
        f.update(residual_data=str(path),residual_sha256=sha(path))
        write(ROOT/'controllers'/f"{f['fold']}_TEACHER_LINEAGE.json",{'fold':f['fold'],'traces':f['teacher_traces'],
             'every_fit_target_excluded_from_its_teacher_fit':True,'held_out_query_labels_absent_in_all_teacher_inputs':True,
             'OOF_complete':True,'in_sample_teacher_used_for_residual_targets':False})
    write(ROOT/'TEACHERS_READY.json',session)

def run(mode):
    session=read(ROOT/'SESSION.json');lock=ROOT/'DRIVER.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        for n,h in session['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Session source changed')
        if mode=='teachers':
            stats=batch(session['teacher_jobs']);assemble_teachers(session);write(ROOT/'TEACHER_BATCH.json',stats)
        else:
            from controller import explore
            explore(read(ROOT/'TEACHERS_READY.json'),batch)
    except Exception:
        import traceback
        write(ROOT/f'{mode.upper()}_FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','teachers','explore']);a=p.parse_args()
    prepare() if a.mode=='prepare' else run(a.mode)
