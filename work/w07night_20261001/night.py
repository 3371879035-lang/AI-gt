"""Finite overnight training. Source branch is read-only to Actions.
W07b proxies are fold-local refits, NOT the scored 322-row deployment object.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,importlib.util,sys,time,traceback
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
GROUPS=[['cold_air_press','hot_air_press','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio'],['hot_air_temp','furnace_top_temp_avg','furnace_throat_temp','air_speed'],['pig','all_quality','consumption','fuel_rate','coke_rate','coal_rate','gas_rate','humidity'],['air_volume','oxygen','spout_no']]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def allowed(deadline,now=None):
    d=datetime.fromisoformat(deadline);n=datetime.now(timezone.utc) if now is None else datetime.fromisoformat(now)
    if n.tzinfo is None or d.tzinfo is None:raise ValueError('Timezone required')
    return n<d

def guard():
    if not allowed(read(HERE/'SESSION.json')['deadline']):raise TimeoutError('Authorized session ended')
def compose(parent,t):
    p=np.asarray(parent,float);t=np.asarray(t,float)
    if p.ndim!=2 or p.shape[1]!=2 or t.shape!=(len(p),) or not np.isfinite(t).all() or (t<=0).any():raise ValueError('Bad predictions')
    q=p.copy();q[:,1]=t;assert np.array_equal(q[:,0],p[:,0]);return q

def combine(b,experts,base,top):
    if experts.ndim!=2 or experts.shape[1]!=19 or len(base)!=7 or len(top)!=16:raise ValueError('W07b identity mismatch')
    return .35*b+.15*experts[:,base].mean(1)+.5*experts[:,top].mean(1)
def calibrate(fit_raw,fit_reference,query):
    c=float(np.mean(fit_raw-fit_reference));return query-c,c

def validate_job(j,outer_train,inner_train,role):
    a,b=set(j['fit']),set(j['query'])
    if not a or not b or a&b or len(a)!=len(j['fit']) or len(b)!=len(j['query']) or not a<=set(outer_train):raise ValueError('Row isolation')
    if role in ('inner_oof','inner_stop') and not a<=set(inner_train):raise ValueError('Inner-stop leakage')

def mod(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def source():return REPO/'research/five_candidates_20260930'
def definition():
    f=read(source()/'FROZEN_SELECTION.json');c=next(c for c in f['candidates'] if c.get('kind')=='w07b')
    assert len(c['members'])==19 and len(c['roles']['base6'])==7 and len(c['roles']['top16'])==16
    return c,{j['id']:j for j in f['jobs']}

def g0(folder,fold):
    root=Path(folder)/'cache'/fold;m=read(root/'MANIFEST.json');s=m['identity']['splits'];meta=read(root/'PACK.json')
    if meta['context']!=m['key'] or sha(root/'PACK.npz')!=meta['sha256']:raise ValueError('G0 pack integrity')
    with np.load(root/'PACK.npz',allow_pickle=False) as z:p={k:z[k].copy() for k in z.files}
    for k in ('train','valid','inner_train','inner_stop'):
        if p[k].tolist()!=s[k]:raise ValueError('Index mismatch')
    for j in s['jobs']:validate_job(j,s['train'],s['inner_train'],j['role'])
    return root,m,p

def data(m):
    v=REPO/'work/v20y_final_20260926'
    for n,h in m['identity']['data_hashes'].items():
        if sha(v/'data'/n)!=h:raise ValueError('Data hash mismatch')
    c=mod('_oct_core',v/'core.py');d=c.read_train(v/'data');names=list(c.ALL_FEATURES)
    return d[names].to_numpy(float),d[['tap_iron','tap_time_len']].to_numpy(float),names

def fixed_expert(d,recipe,x,y,xe,names,epochs):
    p=d.validate_recipe(recipe);ids=[names.index(n) for n in p['input_features']]
    infer,meta=d._stage(x[:,ids],y,[1],p,260927,epochs=epochs)
    q=infer(xe[:,ids]);return q[:,0],meta

def parent_task(folder,fold,index,out):
    guard();start=time.monotonic();root,m,pack=g0(folder,fold);x,y,names=data(m)
    j=m['identity']['splits']['jobs'][index];jid=f"{j['role']}_{j['index']}";dest=Path(out)/fold/jid;dest.mkdir(parents=True,exist_ok=True)
    receipt=read(root/'results'/jid/'DONE.json');file=root/'results'/jid/'predictions.npz'
    if sha(file)!=receipt['prediction_sha256'] or receipt['task']['context']!=m['key']:raise ValueError('Parent component integrity')
    with np.load(file,allow_pickle=False) as a:
        tr=a['fit'];va=a['query'];iron=a['parent'][:,0].copy();six=a['experts'].copy();M=.75*a['v20y'][:,1]+.25*a['residual'][:,1]
    if tr.tolist()!=j['fit'] or va.tolist()!=j['query']:raise ValueError('Component rows')
    c,jobs=definition();d=mod('_oct_distribution',source()/'source/distribution.py');members=[];metas=[]
    import torch
    torch.set_num_threads(1)
    # Keep the historical B correction explicit; these are fold-local re-fits.
    q205,md205=fixed_expert(d,m['identity']['product'],x[tr],y[tr],x[va],names,205)
    q290,md290=fixed_expert(d,m['identity']['product'],x[tr],y[tr],x[va],names,290)
    B=M+.5*(q290-q205)
    for member in c['members']:
        guard();idx=member['index']
        if 'rebuilt_job' not in member:
            assert member['seed']==m['identity']['seeds'][idx];members.append(six[:,idx]);continue
        job=jobs[member['rebuilt_job']];module=mod('_oct_'+job['module'].replace('.','_'),source()/'source'/job['module'])
        pred,meta=module.fit_predict(job['recipe'],x[tr],y[tr],x[va],seed=job['seed'],feature_names=names)
        members.append(pred[:,1]);metas.append({'id':job['id'],'seed':job['seed'],'selected_epochs':meta['selected_epochs'],'seconds':meta.get('runtime_seconds'),'curve':meta.get('curve'),'inner_curve':meta.get('inner',{}).get('curve')})
        cp=getattr(module,'EXPORTED_CHECKPOINT',None)
        if cp is None:raise RuntimeError('New-member checkpoint missing')
        torch.save(cp,dest/(job['id']+'.pt'))
        print('PARENT_MEMBER_DONE',fold,jid,job['id'],flush=True)
    E=np.column_stack(members);raw=combine(B,E,c['roles']['base6'],c['roles']['top16']);t2=.5*B+.5*six.mean(1)
    np.savez_compressed(dest/'pred.npz',fit=tr,query=va,iron=iron,raw=raw,t2=t2,base=B,members=E)
    write(dest/'DONE.json',{'status':'completed','fold':fold,'job':j,'source_commit':read(HERE/'SESSION.json')['parent_source'],'parent_context':m['key'],'seconds':time.monotonic()-start,'prediction_sha256':sha(dest/'pred.npz'),'member_fits':metas,'fixed_epoch_correction':[205,290],'scope':'fold-local W07b-family proxy; original scored prediction not reproduced or replaced','calibration_pending':True})

def assemble(folder,parents,fold):
    root,m,pack=g0(folder,fold);s=m['identity']['splits'];candidate,_=definition()
    base_idx=candidate['roles']['base6'];top_idx=candidate['roles']['top16']
    roles={'outer':'valid','full_oof':'train','inner_oof':'inner_train','inner_stop':'inner_stop'}
    names=('iron','raw','t2','base','base7','top16')
    arrays={k:{n:np.full(len(pack[k]),np.nan) for n in names} for k in ('train','valid','inner_train','inner_stop')}
    seen={k:set() for k in arrays};index={k:{v:i for i,v in enumerate(pack[k])} for k in arrays}
    for j in s['jobs']:
        k=roles[j['role']];dest=Path(parents)/fold/f"{j['role']}_{j['index']}";meta=read(dest/'DONE.json')
        if meta['parent_context']!=m['key'] or sha(dest/'pred.npz')!=meta['prediction_sha256']:raise ValueError('New parent integrity')
        with np.load(dest/'pred.npz',allow_pickle=False) as z:
            if z['fit'].tolist()!=j['fit'] or z['query'].tolist()!=j['query']:raise ValueError('New parent rows')
            if seen[k]&set(j['query']):raise ValueError('Duplicate OOF rows')
            ii=[index[k][v] for v in j['query']]
            arrays[k]['iron'][ii]=z['iron'];arrays[k]['raw'][ii]=z['raw'];arrays[k]['t2'][ii]=z['t2'];arrays[k]['base'][ii]=z['base']
            arrays[k]['base7'][ii]=z['members'][:,base_idx].mean(1);arrays[k]['top16'][ii]=z['members'][:,top_idx].mean(1)
        seen[k].update(j['query'])
    for k in arrays:
        if not all(np.isfinite(v).all() for v in arrays[k].values()):raise ValueError('Incomplete new parent')
    for k in arrays:
        fit_side='inner_train' if k.startswith('inner') else 'train'
        t,c=calibrate(arrays[fit_side]['raw'],arrays[fit_side]['t2'],arrays[k]['raw'])
        pack['w07_'+k]=np.column_stack([arrays[k]['iron'],t]);pack['shift_'+k]=c
        components=np.column_stack([arrays[k]['base']-c,arrays[k]['base7']-c,arrays[k]['top16']-c])
        if not np.allclose(components@np.array([.35,.15,.5]),t,rtol=0,atol=2e-5):raise ValueError('W07 component reconstruction mismatch')
        pack['w07_components_'+k]=components
    return pack,m

def metric(y,p):
    a=np.abs(y-p).sum(0);b=np.abs(y).sum(0)
    return {'score':float(max(0,100-50*(a/b).sum())),'absolute_error_sum':a.tolist(),'label_sum':b.tolist(),'n':len(y)}

def model_task(folder,parents,fold,arm,out):
    from model import fit,evaluate,load
    import torch
    start=time.monotonic();guard();pack,m=assemble(folder,parents,fold);x,y,names=data(m)
    tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')]
    groups=[[names.index(n) for n in g] for g in GROUPS];session=read(HERE/'SESSION.json');cfg=session['arms'][arm]
    dest=Path(out)/fold/arm;dest.mkdir(parents=True,exist_ok=True);records=[];preds=[]
    parent=pack['w07_valid'];bm=metric(y[va],parent)
    if arm=='r09':
        from g05 import run_r09
        rec=run_r09(pack,x,y,groups,session,dest,fold,start,metric,compose,sha,fit,evaluate)
        write(dest/'REPORT.json',rec)
        return
    if arm=='common':
        from model import fit_common_error,evaluate_common,select_common_alpha,save_common,load_common
        inner_state=fit_common_error(x[it],y[it,1],pack['w07_inner_train'][:,1],pack['w07_components_inner_train'],groups)
        inner_candidate,inner_diag=evaluate_common(inner_state,x[st],pack['w07_inner_stop'][:,1],pack['w07_components_inner_stop'],alpha=1.0)
        alpha,alpha_meta=select_common_alpha(y[st,1],pack['w07_inner_stop'][:,1],inner_candidate)
        full_state=fit_common_error(x[tr],y[tr,1],pack['w07_train'][:,1],pack['w07_components_train'],groups)
        raw,diag=evaluate_common(full_state,x[va],parent[:,1],pack['w07_components_valid'],alpha=1.0)
        final,_=evaluate_common(full_state,x[va],parent[:,1],pack['w07_components_valid'],alpha=alpha)
        pred=compose(parent,final);cm=metric(y[va],pred);rawm=metric(y[va],compose(parent,raw))
        ck=dest/'common.json';save_common(ck,full_state);loaded=load_common(ck);q,_=evaluate_common(loaded,x[va],parent[:,1],pack['w07_components_valid'],alpha=alpha)
        if not np.array_equal(q,final):raise AssertionError('Common-error checkpoint roundtrip mismatch')
        np.savez_compressed(dest/'ensemble.npz',valid=va,parent=parent,pred=pred,raw_time=raw,y=y[va],correction=diag['log_correction'])
        rec={'seed':None,'selected_alpha':alpha,'alpha_selection':alpha_meta,'delta':cm['score']-bm['score'],
             'raw_metrics':rawm,'checkpoint_sha256':sha(ck),'roundtrip_exact':True,'parameters':full_state['parameters'],
             'correction_mae':float(np.abs(diag['log_correction']).mean()),'correction_max_abs':float(np.abs(diag['log_correction']).max())}
        write(dest/'REPORT.json',{'status':'completed','arm':arm,'fold':fold,'parent_metrics':bm,'metrics':cm,'delta':cm['score']-bm['score'],
             'workers':[rec],'seconds':time.monotonic()-start,'parent_context':m['key'],'parent_kind':'W07b-family nested refit proxy, not original scored weights',
             'calibration_shift':pack['shift_valid'],'inner_calibration_shift':pack['shift_inner_stop'],'official_score_used_for_fit':False,
             'test_data_read':False,'submission_created':False,'scope':'Deterministic low-capacity W07b common-error specialist with inner-stop shrinkage and exact-parent alpha=0 fallback.'})
        print('FIT_COMPLETE',arm,fold,'alpha',alpha,rec['delta'],flush=True);return
    for seed in session['candidate_seeds']:
        guard();_,inner=fit(x[it],y[it,1],pack['w07_inner_train'][:,1],pack['w07_components_inner_train'],groups,cfg,seed,stop=(x[st],y[st,1],pack['w07_inner_stop'][:,1],pack['w07_components_inner_stop']))
        net,state=fit(x[tr],y[tr,1],pack['w07_train'][:,1],pack['w07_components_train'],groups,cfg,seed,epochs=inner['selected_epochs'])
        raw,aux=evaluate(net,state,x[va],parent[:,1],pack['w07_components_valid']);zero,_=evaluate(net,state,x[va],parent[:,1],pack['w07_components_valid'],steps=0)
        # Epoch-0 choice always means exact frozen-parent fallback.
        active=inner['selected_epochs']>0;t=raw if active else parent[:,1].copy();pred=compose(parent,t)
        f=dest/f'model_{seed}.pt';torch.save({'weights':net.state_dict(),'state':state},f)
        re,rs=load(f);q,_=evaluate(re,rs,x[va],parent[:,1],pack['w07_components_valid']);assert np.array_equal(q,raw)
        payload={'valid':va,'parent':parent,'pred':pred,'raw_time':raw,'zero_step':zero,'y':y[va],'components':pack['w07_components_valid'],'energy':aux['energy'],'precision':aux['precision'],'weights':aux['weights'],'disagreement':aux['disagreement']}
        if 'risk' in aux:payload['risk']=aux['risk']
        np.savez_compressed(dest/f'pred_{seed}.npz',**payload)
        cm=metric(y[va],pred);rec={'seed':seed,'selected_epochs':inner['selected_epochs'],'inner_curve':inner['curve'],'refit_curve':state['curve'],'metrics':cm,'delta':cm['score']-bm['score'],'raw_metrics':metric(y[va],compose(parent,raw)),'zero_step_metrics':metric(y[va],compose(parent,zero)),'weight_mean':aux['weights'].mean(0).tolist(),'precision_mean':aux['precision'].mean(0).tolist(),'checkpoint_sha256':sha(f),'roundtrip_exact':True,'parameters':state['parameters']}
        if 'risk' in aux:rec['risk_mean']=aux['risk'].mean(0).tolist()
        records.append(rec)
        preds.append(t);print('FIT_COMPLETE',arm,fold,seed,records[-1]['delta'],flush=True)
    pred=compose(parent,np.mean(preds,axis=0));cm=metric(y[va],pred)
    np.savez_compressed(dest/'ensemble.npz',valid=va,parent=parent,pred=pred,y=y[va])
    write(dest/'REPORT.json',{'status':'completed','arm':arm,'fold':fold,'parent_metrics':bm,'metrics':cm,'delta':cm['score']-bm['score'],'workers':records,'seconds':time.monotonic()-start,'parent_context':m['key'],'parent_kind':'W07b-family nested refit proxy, not original scored weights','calibration_shift':pack['shift_valid'],'inner_calibration_shift':pack['shift_inner_stop'],'official_score_used_for_fit':False,'test_data_read':False,'submission_created':False,'scope':'Historical folds and frozen member selection were reused; this is development, not independent confirmation'})

def smoke(folder,fold,out):
    from model import fit,evaluate,load
    import torch
    root,m,pack=g0(folder,fold);x,y,names=data(m);groups=[[names.index(n) for n in g] for g in GROUPS]
    c,jobs=definition();assert all(j['rebuilt_job'] in jobs for j in c['members'] if 'rebuilt_job' in j)
    tr=pack['train'][:64];va=pack['valid'][:8];p=np.full(64,float(np.median(y[tr,1])))
    # Synthetic component geometry exactly reconstructs p under frozen weights.
    d1=.01*np.tanh(x[tr,0]);d2=.01*np.tanh(x[tr,1]);d3=-(.35*d1+.15*d2)/.5
    comp=p[:,None]*(1+np.column_stack([d1,d2,d3]));cv=np.tile(float(np.median(y[tr,1])),(8,3))
    session=read(HERE/'SESSION.json');dest=Path(out);dest.mkdir(parents=True,exist_ok=True)
    pv=np.full(8,float(np.median(y[tr,1])))
    if 'r09' in session['arms']:
        from model import fit_transfer,evaluate_transfer,save_transfer,load_transfer
        tm,ts=fit_transfer(x[tr],y[tr,1],comp[:,0],26100101,epochs=2)
        f=dest/'smoke_r09.pt';save_transfer(f,tm,ts)
        q,_=evaluate_transfer(tm,ts,x[va],cv[:,0],pv);tm2,ts2=load_transfer(f);q2,_=evaluate_transfer(tm2,ts2,x[va],cv[:,0],pv)
        assert np.array_equal(q,q2);epochs=2
    elif 'common' in session['arms']:
        from model import fit_common_error,evaluate_common,save_common,load_common
        state=fit_common_error(x[tr],y[tr,1],p,comp,groups);f=dest/'smoke_common.json';save_common(f,state)
        q,_=evaluate_common(state,x[va],pv,cv,alpha=1.0);state2=load_common(f);q2,_=evaluate_common(state2,x[va],pv,cv,alpha=1.0);assert np.array_equal(q,q2)
        epochs=0
    else:
        cfg=session['arms'].get('rpc3',{'attention':True,'steps':3,'aux':.01})
        net,state=fit(x[tr],y[tr,1],p,comp,groups,cfg,26100101,epochs=2)
        f=dest/'smoke.pt';torch.save({'weights':net.state_dict(),'state':state},f)
        q,_=evaluate(net,state,x[va],pv,cv);m2,s2=load(f);q2,_=evaluate(m2,s2,x[va],pv,cv);assert np.array_equal(q,q2)
        epochs=2
    write(dest/'SMOKE.json',{'status':'completed','actual_training_rows':64,'epochs':epochs,'query_rows':8,'checkpoint_roundtrip_exact':True,'parent_context':m['key'],'w07_member_count':len(c['members']),'scope':'Engineering smoke, not a scored candidate'})
    print('REAL_FIT_RELOAD_SMOKE_PASSED',flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['smoke','parent','model']);a.add_argument('--g0',required=True);a.add_argument('--fold',choices=['dev0','dev1'],default='dev0');a.add_argument('--index',type=int);a.add_argument('--parents');a.add_argument('--arm');a.add_argument('--out',required=True);v=a.parse_args()
    guard()
    if v.mode=='smoke':smoke(v.g0,v.fold,v.out)
    elif v.mode=='parent':parent_task(v.g0,v.fold,v.index,v.out)
    else:model_task(v.g0,v.parents,v.fold,v.arm,v.out)
if __name__=='__main__':main()
