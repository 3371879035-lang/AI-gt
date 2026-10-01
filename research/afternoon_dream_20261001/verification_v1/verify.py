"""Model-selected inner choices frozen before reused outer development checks."""
import argparse,os,shutil,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.model_selection import KFold
from common import ROOT,read,write,sha,disjoint
from resource_runner import batch,identity,alive

SEARCH=ROOT.parent
HISTORY=SEARCH.parent/'self_dream_t2_validation_20261001'

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable verification')
    search=read(SEARCH/'TEACHERS_READY.json');old=read(HISTORY/'SESSION.json');report=read(SEARCH/'REPORT.json')
    jobs=[];folds=[];frozen={}
    graphs=[{'family':'attention','input':'expert_contrast','head':'residual','pc':False,'curriculum':'multi_fit'},
            {'family':'product','input':'expert_contrast','head':'residual','pc':True,'curriculum':'multi_fit'}]
    for i,f in enumerate(old['folds']):
        fold=f['fold'];tree=read(SEARCH/'controllers'/f'{fold}_TREE.json')
        records={r['id']:r for r in tree};choices=[('fold_winner',report['folds'][fold]['best_inner']),('previous_Product_PC',report['folds'][fold]['repeated_Product_PC_control'])]
        for k,g in enumerate(graphs):choices.append(('coherent_'+str(k),next(r for r in tree if r['graph']==g)))
        frozen[fold]=[{'role':role,'graph':r['graph'],'steps':r['selected_steps'],'mix':r['mix'],'source_node':r['id'],'source_job':r['job_id']} for role,r in choices]
        base=HISTORY/'data'/f'{fold}_frozen_refit.npz'
        with np.load(HISTORY/'data'/f'{fold}_outer_teacher_query.npz',allow_pickle=False) as z:x,y,ids,names=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','names')]
        with np.load(base,allow_pickle=False) as z:qids=z['query_ids'].copy()
        disjoint(ids,qids);template=next(j for j in old['teacher_jobs'] if j['id']==f'{fold}_outer_teacher_query');traces=[]
        for count in (2,5):
            for k,(tr,va) in enumerate(KFold(count,shuffle=True,random_state=21001+i+count).split(x)):
                jid=f'{fold}_outer_size{count}_{k}';inp=ROOT/'data'/f'{jid}.npz';inp.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(inp,fit_x=x[tr],fit_y=y[tr],fit_ids=ids[tr],query_x=x[va],query_ids=ids[va],names=names)
                jobs.append(dict(template,id=jid,data=str(inp),data_sha256=sha(inp),out=str(ROOT/'teachers'/jid)))
                traces.append({'job_id':jid,'kind':'size'+str(count),'fit_ids':ids[tr].tolist(),'query_ids':ids[va].tolist(),'fit_rows':len(tr)})
        f2={'fold':fold,'base_data':str(base),'base_sha256':sha(base),'traces':traces,
            'original_final':f['original_final'],'original_final_sha256':f['original_final_sha256'],
            'baseline_source_session':str(HISTORY/'SESSION.json'),'baseline_source_sha256':sha(HISTORY/'SESSION.json')}
        folds.append(f2)
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,snap/n)
    write(ROOT/'FROZEN_CHOICES.json',{'choices':frozen,'search_report_sha256':sha(SEARCH/'REPORT.json'),'frozen_at':datetime.now().astimezone().isoformat(),
             'graphs_epochs_mixes_only_inner_selected':True,'outer_truth_not_read':True})
    write(ROOT/'SESSION.json',{'sources':sources,'folds':folds,'teacher_jobs':jobs,'frozen_choices_sha256':sha(ROOT/'FROZEN_CHOICES.json'),
             'official_training_source_hashes':search['official_training_source_hashes'],'seed':search['seed'],
             'local_only':True,'reused_outer_development_not_untouched_confirmation':True})
    print('Frozen 12 refits and prepared 21 lawful multi-size teacher fits',flush=True)

def assemble(s):
    jobs=[];choices=read(ROOT/'FROZEN_CHOICES.json')['choices']
    for i,f in enumerate(s['folds']):
        if sha(f['base_data'])!=f['base_sha256']:raise ValueError('Matched baseline input changed')
        with np.load(f['base_data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        if 'query_y' in d:raise ValueError('Outer truth in base')
        ids=d['fit_ids'];idx={sid:k for k,sid in enumerate(ids)};counts=np.empty(len(ids))
        for a,b in KFold(3,shuffle=True,random_state=13001+i).split(ids):counts[b]=len(a)
        d['fit_sizes']=counts;d['episode_count']=np.array(0)
        for key in ('x','y','parent','parts','ids','sizes'):d['aug_'+key]=d['fit_'+key].copy()
        for kind in ('size2','size5'):
            p=np.full(len(ids),np.nan);parts=np.full((len(ids),8),np.nan);sizes=np.empty(len(ids));seen=set()
            for t in (t for t in f['traces'] if t['kind']==kind):
                disjoint(t['fit_ids'],t['query_ids']);disjoint(t['fit_ids'],d['query_ids']);disjoint(t['query_ids'],d['query_ids'])
                out=ROOT/'teachers'/t['job_id'];r=read(out/'RESULT.json')
                if r['query_targets_present'] or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Teacher evidence invalid')
                with np.load(out/'prediction.npz',allow_pickle=False) as z:
                    if z['query_ids'].tolist()!=t['query_ids']:raise ValueError('OOF alignment')
                    rows=np.array([idx[sid] for sid in z['query_ids']]);values=z['prediction'][:,1].copy();bank=z['functions'].copy()
                if seen.intersection(rows.tolist()):raise ValueError('OOF duplicate')
                seen.update(rows.tolist());p[rows]=values;parts[rows]=bank;sizes[rows]=t['fit_rows']
            if seen!=set(range(len(ids))) or not np.isfinite(p).all():raise ValueError('Incomplete OOF')
            for key,arr in [('x',d['fit_x']),('y',d['fit_y']),('parent',p),('parts',parts),('ids',ids),('sizes',sizes)]:d['aug_'+key]=np.concatenate([d['aug_'+key],arr])
        inp=ROOT/'data'/f"{f['fold']}_blind_refit.npz";np.savez_compressed(inp,**d)
        for c in choices[f['fold']]:
            jid=f"{f['fold']}_{c['role']}";jobs.append(dict(c,id=jid,fold=f['fold'],script='verification_worker.py',out=str(ROOT/'results'/jid),
                 data=str(inp),data_sha256=sha(inp),sources=s['sources'],seed=s['seed']))
    return jobs

def metrics(s,jobs):
    rows=[]
    for f in s['folds']:
        if sha(f['original_final'])!=f['original_final_sha256']:raise ValueError('Historical local parent changed')
        with np.load(f['original_final'],allow_pickle=False) as z:y,va,parent=z['y'].copy(),z['valid_idx'].copy(),z['parent'].copy()
        fold=f['fold'];controljob=next(j for j in jobs if j['fold']==fold and j['role']=='previous_Product_PC')
        with np.load(Path(controljob['out'])/'prediction.npz',allow_pickle=False) as z:control=z['prediction'].copy()
        historical=HISTORY/'results'/('dev2_frozen_outer' if fold=='dev2' else fold+'_coherent_pc_on')/'prediction.npz'
        with np.load(historical,allow_pickle=False) as z:old=z['prediction'].copy()
        drift=float(np.max(np.abs(control-old)))
        if drift>1e-8:raise ValueError('Repeated matched Product-PC differs from actual local history: '+str(drift))
        for j in (j for j in jobs if j['fold']==fold):
            out=Path(j['out']);r=read(out/'RESULT.json')
            with np.load(out/'prediction.npz',allow_pickle=False) as z:p=z['prediction'].copy()
            base_err=np.abs(y[va,1]-parent[:,1]);control_err=np.abs(y[va,1]-control);err=np.abs(y[va,1]-p);den=np.abs(y[va,1]).sum()
            rows.append({'fold':fold,'role':j['role'],'graph':j['graph'],'steps':j['steps'],'mix':j['mix'],
                'delta_total_vs_matched_T2':float(50*(base_err-err).sum()/den),'delta_total_vs_matched_previous_Product_PC':float(50*(control_err-err).sum()/den),
                'wmape_time':float(err.sum()/den),'previous_Product_PC_control_exact_drift':drift,
                'exact_model_replay':r['exact_model_replay'],'outer_labels_not_used_to_select_epoch':True})
    means={role:float(np.mean([r['delta_total_vs_matched_previous_Product_PC'] for r in rows if r['role']==role])) for role in {r['role'] for r in rows}}
    write(ROOT/'REPORT.json',{'status':'FROZEN_MATCHED_OUTER_VERIFICATION_COMPLETED','results':rows,'mean_deltas_vs_previous_Product_PC':means,
          'local_only':True,'reused_development_outer':True,'confirmation_not_opened':True,'official_reward_used':False,
          'submission_created':False,'deployment_parent_changed':False})

def run():
    lock=ROOT/'DRIVER.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',{'identity':identity(os.getpid()),'started_at':datetime.now().astimezone().isoformat()})
    try:
        s=read(ROOT/'SESSION.json')
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Source changed')
        if sha(ROOT/'FROZEN_CHOICES.json')!=s['frozen_choices_sha256']:raise ValueError('Frozen choice changed')
        write(ROOT/'PHASE.json',{'phase':'outer_multi_size_teacher_fits','jobs':len(s['teacher_jobs'])});batch(s['teacher_jobs'])
        jobs=assemble(s);write(ROOT/'FROZEN_JOBS.json',jobs);write(ROOT/'PHASE.json',{'phase':'blind_frozen_refits','jobs':len(jobs)});batch(jobs)
        metrics(s,jobs);write(ROOT/'PHASE.json',{'phase':'matched_verification_complete_requires_supervisor'})
        print('Matched verification complete; report remains local development evidence',flush=True)
    except Exception:write(ROOT/'FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:lock.unlink(missing_ok=True)

def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps({'time':datetime.now().astimezone().isoformat(),'driver_alive':bool(d and alive(d['identity'])),
           'driver':d,'phase':read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else None,
           'live':read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,'teacher_completed':len(list((ROOT/'teachers').glob('*/RESULT.json'))),
           'refits_completed':len(list((ROOT/'results').glob('*/RESULT.json'))),'report':read(ROOT/'REPORT.json') if (ROOT/'REPORT.json').exists() else None,
           'failures':[str(p) for folder in ('teachers','results') for p in (ROOT/folder).glob('*/FAILED.json')]},ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.mode]()
