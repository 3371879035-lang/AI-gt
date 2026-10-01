"""Post-freeze outer check against actual matching reconstructed T2 history."""
from pathlib import Path
import os,argparse,shutil,time
import numpy as np
from sklearn.model_selection import KFold
from common import ROOT,read,write,sha,disjoint
from run import batch

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Validation session immutable')
    source=ROOT.parent/'self_dream_t2_20261001';choices=read(source/'FROZEN_INNER_CHOICES.json');s=read(source/'SESSION.json')
    original=read(ROOT.parent/'self_dream_v2_20261001'/'SESSION.json')
    with np.load(ROOT.parent/'context_dream_20261001'/'data/dataset.npz',allow_pickle=False) as z:
        x,y,ids,names=[z[k].copy() for k in ('X','y','ids','names')]
    teacherjobs=[];folds=[];contract=s['teacher_jobs'][0]['source_contract'];cp=s['teacher_jobs'][0]['canonical_parent']
    for i,f in enumerate(original['folds']):
        with np.load(f['final_data'],allow_pickle=False) as z:tr,va=z['train_idx'].copy(),z['valid_idx'].copy()
        disjoint(tr,va);splits=[('query',tr,va)]
        for k,(a,b) in enumerate(KFold(3,shuffle=True,random_state=13001+i).split(tr)):splits.append((f'oof{k}',tr[a],tr[b]))
        traces=[]
        for role,a,b in splits:
            jid=f"{f['fold']}_outer_teacher_{role}";inp=ROOT/'data'/f'{jid}.npz';inp.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(inp,fit_x=x[a],fit_y=y[a],fit_ids=ids[a],query_x=x[b],query_ids=ids[b],names=names)
            teacherjobs.append({'id':jid,'data':str(inp),'data_sha256':sha(inp),'out':str(ROOT/'teachers'/jid),
                'script':'teacher_worker.py','canonical_parent':cp,'source_contract':contract,
                'official_source_hashes':s['official_training_source_hashes']})
            traces.append({'role':role,'job_id':jid,'fit_ids':ids[a].tolist(),'query_ids':ids[b].tolist()})
        # Metrics are only read after frozen inference jobs complete.
        folds.append({'fold':f['fold'],'train_idx':tr.tolist(),'valid_idx':va.tolist(),
            'original_final':f['final_data'],'original_final_sha256':f['final_sha256'],'teacher_traces':traces,
            'frozen_choice':choices[f['fold']]})
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,snap/n)
    write(ROOT/'SESSION.json',{'sources':sources,'teacher_jobs':teacherjobs,'folds':folds,
        'parent_search_choice_sha256':sha(source/'FROZEN_INNER_CHOICES.json'),'dataset_sha256':s['dataset_sha256'],
        'official_training_source_hashes':s['official_training_source_hashes'],'candidate_graph_steps_mix_frozen_before_outer':True,
        'outer_queries_excluded_from_all_fit_labels':True,'old_outer_development_rows_reused':True,'confirmation_not_opened':True,
        'random_seed':s['random_seed'],'local_only':True,'submission_created':False})
    print('Frozen outer protocol: 12 cold teacher fits; no outer-label early stopping or graph selection',flush=True)

def assemble(session):
    dataset=ROOT.parent/'context_dream_20261001'/'data/dataset.npz'
    if sha(dataset)!=session['dataset_sha256']:raise ValueError('Data changed')
    with np.load(dataset,allow_pickle=False) as z:x,y,ids=[z[k].copy() for k in ('X','y','ids')]
    jobs=[]
    for f in session['folds']:
        tr,va=np.asarray(f['train_idx']),np.asarray(f['valid_idx']);idx={sid:i for i,sid in enumerate(ids[tr])}
        oof=np.full(len(tr),np.nan);functions=np.full((len(tr),8),np.nan);covered=set();qp=None
        for trace in f['teacher_traces']:
            path=ROOT/'teachers'/trace['job_id'];r=read(path/'RESULT.json')
            if r['query_targets_present'] or not r['exact_model_replay'] or sha(path/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Teacher integrity')
            disjoint(trace['fit_ids'],trace['query_ids'])
            with np.load(path/'prediction.npz',allow_pickle=False) as z:p,bank,qids=z['prediction'].copy(),z['functions'].copy(),z['query_ids'].copy()
            if trace['role']=='query':
                if not np.array_equal(qids,ids[va]):raise ValueError('Outer query teacher identity')
                qp,qparts=p,bank
            else:
                rows=np.array([idx[sid] for sid in qids])
                if covered.intersection(rows.tolist()):raise ValueError('Duplicate teacher OOF')
                covered.update(rows.tolist());oof[rows]=p[:,1];functions[rows]=bank
        if len(covered)!=len(tr) or not np.isfinite(oof).all():raise ValueError('Incomplete OOF')
        if sha(f['original_final'])!=f['original_final_sha256']:raise ValueError('Historical matched T2 changed')
        with np.load(f['original_final'],allow_pickle=False) as z:historical=z['parent'].copy()
        # Same training rows, order, source, recipe, all teacher components. Fail
        # closed if the cold parent drifts from the documented historical parent.
        drift=float(np.max(np.abs(qp-historical)))
        if not np.allclose(qp,historical,rtol=0,atol=1e-8):raise ValueError(f'Matched parent mismatch {f["fold"]}: {drift}')
        inp=ROOT/'data'/f"{f['fold']}_frozen_refit.npz"
        np.savez_compressed(inp,fit_x=x[tr],fit_y=y[tr,1],fit_parent=oof,fit_parts=functions,fit_ids=ids[tr],
            query_x=x[va],query_parent=qp[:,1],query_parts=qparts,query_ids=ids[va])
        c=f['frozen_choice'];jid=f"{f['fold']}_frozen_outer"
        jobs.append({'id':jid,'fold':f['fold'],'graph':c['graph'],'steps':c['selected_steps'],'mix':c['mix'],
            'script':'validation_worker.py','out':str(ROOT/'results'/jid),'data':str(inp),'data_sha256':sha(inp),
            'seed':session['random_seed'],'sources':session['sources']})
        write(ROOT/'controllers'/f"{f['fold']}_PARENT_MATCH.json",{'max_absolute_drift_from_historical':drift,
            'exact':bool(np.array_equal(qp,historical)),'atol':1e-8,'every_oof_target_excluded_from_teacher_fit':True})
    return jobs

def execute():
    s=read(ROOT/'SESSION.json');fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Frozen source changed')
        teacherstats=batch(s['teacher_jobs']);jobs=assemble(s);write(ROOT/'FROZEN_REFIT_JOBS.json',jobs);refitstats=batch(jobs)
        finals=[]
        for f,j in zip(s['folds'],jobs):
            r=read(Path(j['out'])/'RESULT.json')
            with np.load(Path(j['out'])/'prediction.npz',allow_pickle=False) as z:pred=z['prediction'].copy()
            with np.load(f['original_final'],allow_pickle=False) as z:y,va,parent=z['y'].copy(),z['valid_idx'].copy(),z['parent'].copy()
            output=parent.copy();output[:,1]=pred;wm=np.abs(y[va]-output).sum(0)/np.abs(y[va]).sum(0);old=np.abs(y[va]-parent).sum(0)/np.abs(y[va]).sum(0)
            difference=np.abs(y[va,1]-parent[:,1])-np.abs(y[va,1]-pred);rng=np.random.default_rng(903)
            boots=50*difference[rng.integers(len(va),size=(1000,len(va)))].sum(1)/np.abs(y[va,1]).sum()
            interval=np.quantile(boots,[.025,.975]).tolist()
            finals.append({'fold':f['fold'],'graph':j['graph'],'steps':j['steps'],'mix':j['mix'],
                'local_parent_score':float(100-50*old.sum()),'local_score':float(100-50*wm.sum()),
                'delta_total_vs_matched_T2':float(50*(old[1]-wm[1])),'paired_sampling_interval_95':interval,
                'wmape_time':float(wm[1]),'parent_wmape_time':float(old[1]),'exact_model_replay':r['exact_model_replay'],
                'old_development_outer_reused':True,'outer_not_used_by_current_controller_or_refit':True})
        report={'status':'FROZEN_OUTER_CHECK_COMPLETED','finals':finals,'teacher_batch':teacherstats,'refit_batch':refitstats,
            'mean_delta_total_vs_matched_T2':float(np.mean([f['delta_total_vs_matched_T2'] for f in finals])),
            'positive_folds':sum(f['delta_total_vs_matched_T2']>0 for f in finals),'local_only':True,
            'same_local_historical_parent_verified':True,'confirmation_not_opened':True,
            'no_official_feedback_reward':True,'no_external_weights_or_data':True,'submission_created':False,'deployment_parent_changed':False}
        write(ROOT/'REPORT.json',report);print(report,flush=True)
    except Exception:
        import traceback
        write(ROOT/'VALIDATION_FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);a=p.parse_args();prepare() if a.mode=='prepare' else execute()
