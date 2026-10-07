"""Audited row alignment of official nested teacher Jacobians, inner only."""
import argparse,os,shutil,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha
from resource_runner import batch,identity,alive

AFTERNOON=Path(r'D:\AI+钢铁\research\afternoon_dream_20261001')
ORIGINAL=AFTERNOON.parent/'self_dream_t2_20261001'

def prepare():
    if(ROOT/'SESSION.json').exists():raise FileExistsError('Immutable outer derivative cache')
    original=read(AFTERNOON.parent/'self_dream_t2_validation_20261001/SESSION.json');sizes=read(AFTERNOON/'verification_v1/SESSION.json');nested=read(AFTERNOON/'pair_teacher_cache_v8/SESSION.json');ready=read(AFTERNOON/'pair_teacher_cache_v8/READY.json')
    originals={j['id']:j for j in original['teacher_jobs']};sizejobs={j['id']:j for j in sizes['teacher_jobs']};memory={j['id']:j for j in nested['teacher_jobs']};jobs={}
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for name in sources:shutil.copy2(ROOT/name,snap/name)
    def add(j):
        jid='effect_'+j['id'];jobs[jid]=dict(id=jid,script='effect_worker.py',out=str(ROOT/'results'/jid),original=j,sources=sources);return jid
    folds=[]
    for f in nested['folds']:
        fold=f['fold'];o=next(x for x in original['folds'] if x['fold']==fold);sz=next(x for x in sizes['folds'] if x['fold']==fold);inp=next(x for x in ready['folds'] if x['fold']==fold)
        records=dict(query=[add(originals[fold+'_outer_teacher_query'])],fit=[add(originals[t['job_id']]) for t in o['teacher_traces'] if t['role']!='query'])
        for kind in ('size2','size5'):records[kind]=[add(sizejobs[t['job_id']]) for t in sz['traces'] if t['kind']==kind]
        for ep in f['episodes']:
            e=ep['episode'];records[f'e{e}_query']=[add(originals[Path(ep['query_teacher']).name])];records[f'e{e}_memory']=[add(memory[t['job_id']]) for t in ep['traces']]
            for t in ep['traces']:
                j=memory[t['job_id']]
                if sha(j['data'])!=j['data_sha256']:raise ValueError('Nested teacher input changed')
                with np.load(j['data'],allow_pickle=False) as z:
                    if np.intersect1d(ep['query_ids'],z['fit_ids']).size or np.intersect1d(ep['query_ids'],z['query_ids']).size:raise ValueError('Episode query in memory teacher source')
        folds.append(dict(fold=fold,inner_data=inp['data'],inner_data_sha256=inp['data_sha256'],records=records))
    write(ROOT/'SESSION.json',dict(sources=sources,jobs=list(jobs.values()),folds=folds,no_outer_truth_in_cache=True,confirmation_not_opened=True,nested_teacher_query_exclusion_rechecked_from_actual_inputs=True))
    print('Frozen '+str(len(jobs))+' target-blind outer derivative jobs, no teacher retraining',flush=True)


def assemble(s):
    jobmap={j['id']:j for j in s['jobs']};folds=[]
    def aligned(jobs,ids):
        first_out=Path(jobmap[jobs[0]]['out'])
        with np.load(first_out/'signature.npz',allow_pickle=False) as first:columns=first['signature_names'].copy()
        value=np.full((len(ids),len(columns)),np.nan);lookup={i:k for k,i in enumerate(ids)};seen=set()
        for jid in jobs:
            out=Path(jobmap[jid]['out']);r=read(out/'RESULT.json')
            if r['query_targets_present'] or sha(out/'signature.npz')!=r['signature_sha256']:raise ValueError('Invalid gradient source')
            with np.load(out/'signature.npz',allow_pickle=False) as z:
                if not np.array_equal(z['signature_names'],columns):raise ValueError('Named effect coordinates differ')
                rows=np.array([lookup[i] for i in z['query_ids']])
                if seen.intersection(rows.tolist()):raise ValueError('Duplicate derivative assignment')
                value[rows]=z['signature'];seen.update(rows.tolist())
        if len(seen)!=len(ids) or not np.isfinite(value).all():raise ValueError('Gradient rows missing')
        return value
    for f in s['folds']:
        if sha(f['inner_data'])!=f['inner_data_sha256']:raise ValueError('Inner source changed')
        with np.load(f['inner_data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        rr=f['records']
        with np.load(Path(jobmap[rr['fit'][0]]['out'])/'signature.npz',allow_pickle=False) as example:d['signature_names']=example['signature_names'].copy()
        d['fit_signature']=aligned(rr['fit'],d['fit_ids']);d['query_signature']=aligned(rr['query'],d['query_ids'])
        d['aug_signature']=np.concatenate([d['fit_signature'],aligned(rr['size2'],d['fit_ids']),aligned(rr['size5'],d['fit_ids'])])
        for e in range(3):
            for prefix in ('query','memory'):d[f'e{e}_{prefix}_signature']=aligned(rr[f'e{e}_{prefix}'],d[f'e{e}_{prefix}_ids'])
        dest=ROOT/'data'/f"{f['fold']}_signature_inner.npz";dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**d)
        folds.append(dict(fold=f['fold'],data=str(dest),data_sha256=sha(dest),original_inner_source_sha256=f['inner_data_sha256'],reference_owner='same actual hierarchical_v11 stronger local inner ancestor'))
    write(ROOT/'READY.json',dict(status='OUTER_CHANNEL_SIGNATURE_BLIND_READY',folds=folds,source_cache_sha256=sha(ROOT/'SESSION.json'),official_FIT_nested_sources_only=True,outer_query_targets_absent=True,confirmation_not_opened=True))

def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);write(ROOT/'DRIVER.json',dict(identity=identity(os.getpid()),started_at=datetime.now().astimezone().isoformat()))
    try:
        s=read(ROOT/'SESSION.json')
        for name,h in s['sources'].items():
            if sha(ROOT/name)!=h or sha(ROOT/'snapshots/frozen'/name)!=h:raise ValueError('Frozen source changed')
        write(ROOT/'PHASE.json',dict(phase='lawful_expert_channel_outer_cache',jobs=len(s['jobs'])));batch(s['jobs'])
        if any(not(Path(j['out'])/'RESULT.json').exists() for j in s['jobs']):raise RuntimeError('Incomplete derivative batch')
        assemble(s);write(ROOT/'PHASE.json',dict(phase='ready_for_independent_frozen_channel_refits'))
    except Exception:write(ROOT/'FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)

def snapshot():
    d=read(ROOT/'DRIVER.json') if(ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps(dict(driver=d,driver_alive=bool(d and alive(d['identity'])),phase=read(ROOT/'PHASE.json') if(ROOT/'PHASE.json').exists() else None,live=read(ROOT/'LIVE.json') if(ROOT/'LIVE.json').exists() else None,completed=len(list((ROOT/'results').glob('*/RESULT.json'))),failures=[str(p) for p in (ROOT/'results').glob('*/FAILED.json')],driver_failure=read(ROOT/'FAILED.json') if(ROOT/'FAILED.json').exists() else None,ready=(ROOT/'READY.json').exists()),ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.mode]()
