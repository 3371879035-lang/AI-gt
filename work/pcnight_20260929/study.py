"""Finite, agent-authored PC experiments; not autonomous code synthesis.

Use parents.build once, then share its nested OOF packs among all child arms.
No test-file reader and no competition-export function exist in this runner.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import argparse,sys,time,traceback,hashlib,json,shutil
from pathlib import Path
import numpy as np
from contracts import read,write,sha,ahash,metrics,compose,allowed_to_start,before_deadline,TARGETS,replay
import parents
from models import train_stage,infer
HERE=Path(__file__).resolve().parent
GROUP_NAMES=[['cold_air_press','hot_air_press','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio'],['hot_air_temp','furnace_top_temp_avg','furnace_throat_temp','air_speed'],['pig','all_quality','consumption','fuel_rate','coke_rate','coal_rate','gas_rate','humidity'],['air_volume','oxygen','spout_no']]

def validate_request(r):
    if r['generation'] not in (0,1,2) or not 2<=len(r['seeds'])<=4 or len(set(r['seeds']))!=len(r['seeds']):raise ValueError('Bounded generation/paired seeds required')
    if not 2<=len(r['arms'])<=6:raise ValueError('Two protected lines and <=6 arms')
    ids=[];protected=set()
    for a in r['arms']:
        if not a.get('hypothesis') or not a['id'].replace('_','').isalnum():raise ValueError('Named hypothesis required')
        c=a['config'];ids.append(a['id'])
        if set(c)-{'attention','steps','latent','energy_weight'}:raise ValueError('Unknown model option')
        if type(c.get('attention',False)) is not bool or c.get('steps',5) not in range(0,11) or c.get('latent',8) not in (4,8,12):raise ValueError('Architecture budget')
        if not 0<=c.get('energy_weight',.001)<=.05:raise ValueError('Objective budget')
        if c.get('steps',5)>0:protected.add(c.get('attention',False))
    if len(set(ids))!=len(ids) or protected!={False,True}:raise ValueError('Both requested PC lines must be present')
    if r['generation'] and (not r.get('based_on') or not r.get('structural_change')):raise ValueError('Feedback evidence and a real mechanism change required')

def validate_lineage(request,root,model_sha):
    if request['generation']==0:return
    if not request.get('feedback_review',{}).get('observed') or not request['feedback_review'].get('decision'):
        raise ValueError('Actual observations and a research decision are required')
    prior=[]
    for ref in request['based_on']:
        p=(Path(root)/ref['path']).resolve()
        if not p.is_relative_to(Path(root).resolve()) or sha(p)!=ref['sha256']:
            raise ValueError('Feedback hash/path mismatch')
        d=read(p)
        if d['generation']!=request['generation']-1 or d['status']!='completed':
            raise ValueError('Only completed preceding-generation outcomes support a child')
        prior.append(d)
    if {d['fold'] for d in prior}!={'dev0','dev1'} or len(prior)!=2:
        raise ValueError('Both predeclared folds must be reviewed')
    if any(d['source_sha256']['models.py']==model_sha for d in prior):
        raise ValueError('Configuration-only rotation is not a new structural generation')

def source_hashes():return {p.name:sha(p) for p in [HERE/n for n in ('contracts.py','models.py','parents.py','study.py')]}

def worker(taskpath):
    start=time.monotonic();task=read(taskpath);out=Path(task['output']);out.mkdir(parents=True,exist_ok=True)
    record=dict(status='failed',task=task)
    try:
        if not before_deadline():raise RuntimeError('Night deadline reached')
        if source_hashes()!=task['sources']:raise ValueError('Frozen code mismatch')
        request=read(task['request']);validate_request(request)
        if sha(task['request'])!=task['request_sha256']:raise ValueError('Frozen proposal changed')
        root=parents.CACHE/task['fold'];pm=read(root/'PACK.json')
        if pm['context']!=task['parent_context'] or sha(root/'PACK.npz')!=pm['sha256']:raise ValueError('Parent pack changed')
        with np.load(root/'PACK.npz',allow_pickle=False) as z:pack={k:z[k].copy() for k in z.files}
        d,names=parents.data();x=d[names].to_numpy(float);y=d[TARGETS].to_numpy(float)
        groups=[[names.index(n) for n in g] for g in GROUP_NAMES]
        tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')]
        config=task['arm']['config'];seed=task['seed']
        _,inner=train_stage(x[it],y[it,1],pack['parent_inner_train'][:,1],groups,config,seed,stop=(x[st],y[st,1],pack['parent_inner_stop'][:,1]))
        net,fit=train_stage(x[tr],y[tr,1],pack['parent_train'][:,1],groups,config,seed,epochs=inner['selected_epochs'])
        normalized=lambda values:np.clip((values-fit['center'])/fit['scale'],-8,8).astype(np.float32)
        time_pred,aux=infer(net,normalized(x[va]),pack['parent_valid'][:,1])
        zero,aux0=infer(net,normalized(x[va]),pack['parent_valid'][:,1],steps=0)
        pred=compose(pack['parent_valid'],time_pred,'time');ablation=compose(pack['parent_valid'],zero,'time')
        # Refit state is frozen before any outer labels are used for metrics.
        import torch
        torch.save(dict(state=net.state_dict(),config=config,groups=groups,names=names,center=fit['center'].tolist(),scale=fit['scale'].tolist()),out/'model.pt')
        np.savez_compressed(out/'prediction.npz',valid=va,pred=pred,parent=pack['parent_valid'],zero_step=ablation,y=y[va],energy=aux['energy_path'],weights=aux['weights'],log_correction=aux['log_correction'])
        bm=metrics(y[va],pack['parent_valid']);cm=metrics(y[va],pred);zm=metrics(y[va],ablation)
        record.update(status='completed',parent_metrics=bm,metrics=cm,delta=cm['score']-bm['score'],zero_step_metrics=zm,iterative_delta=cm['score']-zm['score'],inner_curve=inner['curve'],refit_curve=fit['curve'],selected_epochs=inner['selected_epochs'],parameters=fit['parameters'],parent_exact_bytes_preserved_iron=bool(np.array_equal(pred[:,0],pack['parent_valid'][:,0])),energy_before=float(aux['energy_path'][:,0].mean()),energy_after=float(aux['energy_path'][:,-1].mean()),attention_mean=aux['weights'].mean(0).tolist(),prediction_sha256=sha(out/'prediction.npz'),model_sha256=sha(out/'model.pt'),no_outer_labels_in_fit=True,official_performance=None)
        if source_hashes()!=task['sources']:raise ValueError('Source changed during execution')
    except Exception:record.update(status='failed',error=traceback.format_exc())
    record['seconds']=time.monotonic()-start;write(out/'RESULT.json',record)
    print(json.dumps({k:record[k] for k in ('status','seconds','delta','error') if k in record}),flush=True)
    return 0 if record['status']=='completed' else 1

def run_fold(request_path,fold):
    request_path=Path(request_path).resolve();r=read(request_path);validate_request(r)
    validate_lineage(r,HERE,sha(HERE/'models.py'))
    if not allowed_to_start():raise RuntimeError('No new batch after the night cutoff')
    g=r['generation'];root=HERE/'runs'/f'g{g:02d}'/fold;root.mkdir(parents=True,exist_ok=True)
    reportpath=HERE/'reports'/f'g{g:02d}_{fold}.json'
    if reportpath.exists():raise FileExistsError('Completed report exists: no duplicate generation')
    hashes=source_hashes();write(root/'FROZEN.json',dict(request=r,request_sha256=sha(request_path),sources=hashes))
    snap=root/'source';snap.mkdir(exist_ok=True)
    for name in hashes:shutil.copyfile(HERE/name,snap/name)
    parents.build(fold);parent_meta=read(parents.CACHE/fold/'PACK.json')
    cmds=[];tasks=[]
    for arm in r['arms']:
        for seed in r['seeds']:
            name=f"{arm['id']}_{seed}";out=root/'jobs'/name;tp=root/'queue'/(name+'.json')
            task=dict(id=name,fold=fold,arm=arm,seed=seed,request=str(request_path),request_sha256=sha(request_path),sources=hashes,parent_context=parent_meta['context'],output=str(out))
            write(tp,task);tasks.append(task)
            if not (out/'RESULT.json').exists():cmds.append((name,[sys.executable,str(HERE/'study.py'),'worker',str(tp)]))
    execution=parents.run_commands(cmds,root/'logs')
    results=[read(Path(t['output'])/'RESULT.json') for t in tasks if (Path(t['output'])/'RESULT.json').exists()]
    records=[]
    for arm in r['arms']:
        selected=[z for z in results if z['task']['arm']['id']==arm['id']]
        if len(selected)!=len(r['seeds']) or any(z['status']!='completed' for z in selected):continue
        preds=[];zero=[];seconds=0
        for z in selected:
            p=Path(z['task']['output'])/'prediction.npz'
            if sha(p)!=z['prediction_sha256']:raise ValueError('Prediction corrupted')
            a=np.load(p,allow_pickle=False);preds.append(a['pred'][:,1]);zero.append(a['zero_step'][:,1]);seconds+=z['seconds']
            if len(preds)==1:truth=a['y'];parent=a['parent'];rows=a['valid']
            elif not np.array_equal(rows,a['valid']) or not np.array_equal(parent,a['parent']):raise ValueError('Unmatched ensemble rows/parent')
        pred=compose(parent,np.mean(preds,axis=0),'time');zpred=compose(parent,np.mean(zero,axis=0),'time')
        np.savez_compressed(root/(arm['id']+'_ensemble.npz'),y=truth,valid=rows,parent=parent,pred=pred,zero_step=zpred)
        bm=metrics(truth,parent);cm=metrics(truth,pred);zm=metrics(truth,zpred)
        records.append(dict(id=arm['id'],config=arm['config'],hypothesis=arm['hypothesis'],parent_metrics=bm,metrics=cm,delta=cm['score']-bm['score'],iterative_delta=cm['score']-zm['score'],absolute_error_sum=np.abs(truth-pred).sum(0).tolist(),parent_absolute_error_sum=np.abs(truth-parent).sum(0).tolist(),label_sum=np.abs(truth).sum(0).tolist(),n=len(truth),seconds=seconds,seeds=r['seeds'],single_seed_deltas=[z['delta'] for z in selected],selected_epochs=[z['selected_epochs'] for z in selected],energy_before=[z['energy_before'] for z in selected],energy_after=[z['energy_after'] for z in selected]))
    report=dict(generation=g,fold=fold,status='completed' if len(records)==len(r['arms']) else 'incomplete',source_sha256=hashes,request=r,parent_context=parent_meta['context'],parent_scope='six-seed fold-local research proxy, NOT original 322-row frozen T2',records=records,worker_results=results,execution=execution,final_zip_created=False,test_data_read=False,official_score_used=False,interpretation='Reused development rows; no independent confirmation or autonomous-policy superiority claim')
    for policy in ('recorded','reverse'):
        seq=records if policy=='recorded' else list(reversed(records))
        report.setdefault('realized_sequential_replay',{})[policy]=replay(seq,sum(v['seconds'] for v in records)/2)
    report['replay_scope']='Descriptive replay of executed arms; not unknown-code prediction, not concurrency simulation; no policy promotion from this alone'
    write(reportpath,report);plot_curves(results,root)
    print(json.dumps(dict(report=str(reportpath),status=report['status'],records=[(v['id'],v['delta']) for v in records])),flush=True)

def plot_curves(results,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for r in results:
        if r['status']!='completed':continue
        c=r['inner_curve'];fig,ax=plt.subplots(figsize=(7,4))
        ax.plot([v['epoch'] for v in c],[v['train_wmape'] for v in c],label='Training')
        ax.plot([v['epoch'] for v in c],[v['inner_wmape'] for v in c],label='Inner stop')
        ax.set_xlabel('Epoch');ax.set_ylabel('Time WMAPE');ax.set_title(r['task']['id']);ax.legend();fig.tight_layout()
        fig.savefig(root/(r['task']['id']+'_curve.png'),dpi=130);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','worker']);p.add_argument('target');p.add_argument('--fold',choices=['dev0','dev1']);a=p.parse_args()
    if a.action=='worker':sys.exit(worker(a.target))
    else:run_fold(a.target,a.fold)
