"""Bounded toy engineering checks; no official FIT/query labels."""
from pathlib import Path
import copy,hashlib,json,os,pickle,subprocess,sys,tempfile,time,traceback
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'rank_geometry_recovery_v1'/'snapshot'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def identity():
    import psutil
    p=psutil.Process();return dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def make_parent(folder):
    sys.path.insert(0,str(OLD))
    import numpy as np,torch
    import adapter
    from model import state_hash
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=Path(folder);d.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(391)
    n=160;x=np.empty((n,24));x[:,:21]=rng.normal(size=(n,21));x[:,21]=np.arange(n)%2+1;x[:,22]=100+rng.random(n);x[:,23]=np.nan
    y=np.c_[100+3*rng.random(n),20+np.sin(x[:,0])+rng.random(n)]
    qx=x[:9].copy();qx[:,0]+=.031;fids=np.arange(n)+8000;qids=np.arange(9)+9900
    np.savez(d/'data.npz',fit_x=x,fit_y=y,fit_ids=fids,query_x=qx,query_ids=qids)
    cfg=next(c for c in adapter.configs() if c['origin']=='absolute_time' and c['risk']=='rnc')
    m=adapter.create(cfg).bind_ids(fids,qids)
    m.advance(x,y,2,checkpoint_path=d/'checkpoint.pkl',identity={'synthetic':True})
    (d/'model.pkl').write_bytes(pickle.dumps(m,protocol=5));np.savez(d/'prediction.npz',pred=m.predict(qx,qids),ids=qids)
    cp=pickle.loads((d/'checkpoint.pkl').read_bytes());sources=json.loads((OLD.parent/'SESSION.json').read_text(encoding='utf-8'))['sources']
    r=dict(config=cfg,sources=sources,seed=20261003,completed_steps=2,data_sha256=sha(d/'data.npz'),
        model_sha256=sha(d/'model.pkl'),checkpoint_sha256=sha(d/'checkpoint.pkl'),latest_parameter_sha256=state_hash(m.net.state_dict()),
        preprocessing_sha256=m.pre.digest(),optimizer_tree_sha256=cp['optimizer_tree_sha256'],rng_tree_sha256=cp['rng_tree_sha256'])
    dump(d/'RESULT.json',r)
    dump(d/'warm_parent.json',dict(source_result=str(d/'RESULT.json'),source_RESULT_sha256=sha(d/'RESULT.json'),source_snapshot=str(OLD),sources=sources,
        checkpoint=str(d/'checkpoint.pkl'),checkpoint_sha256=sha(d/'checkpoint.pkl'),model=str(d/'model.pkl'),model_sha256=sha(d/'model.pkl'),data_sha256=sha(d/'data.npz'),base_step=2))
def run():
    started=time.perf_counter();driver=identity();dump(BASE/'MODEL_TEST_DRIVER.json',dict(identity=driver,source_sha256=sha(__file__)))
    import numpy as np,torch
    import adapter as a
    from model import literal_kernel,id_allowed_mask,state_hash
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rows=[]
    def check(name,fn):fn();rows.append(dict(name=name,passed=True))
    def need(v,s):
        if not v:raise AssertionError(s)
    def rejects(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected fail closed')
    with tempfile.TemporaryDirectory(prefix='warm_risk_toy_') as td:
        d=Path(td);r=subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(Path(__file__).resolve()),'--make-parent',str(d/'old')],capture_output=True,text=True,encoding='utf-8')
        need(r.returncode==0,r.stdout+r.stderr)
        old=d/'old';parent=json.loads((old/'warm_parent.json').read_text(encoding='utf-8'))
        with np.load(old/'data.npz',allow_pickle=False) as data:x,y,fids,qx,qids=[data[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')]
        op=a.load_parent_packet(parent['checkpoint']);need(type(op['model']) is a._ParentState,'Legacy canonical pickle class migration')
        with np.load(old/'prediction.npz',allow_pickle=False) as pp:pred=pp['pred'].copy()
        models={};episodes={}
        for cfg in a.configs():
            cfg=copy.deepcopy(cfg);cfg['checkpoints']=[0,1,2];tag=cfg['support_role'];binding=dict(synthetic=True,config=cfg,data_sha256=parent['data_sha256'],sources={n:sha(BASE/n) for n in ('model.py','adapter.py')})
            m=a.create(cfg).bind_ids(fids,qids);p0=d/(tag+'_zero.pkl');m.advance(x,y,0,checkpoint_path=p0,identity=binding,warm_parent=parent)
            cp0=pickle.loads(p0.read_bytes())
            check(tag+'_legacy_state_point0',lambda:need(state_hash(m.net.state_dict())==op['parameter_sha256'] and a.tree_hash(cp0['optimizer'])==op['optimizer_tree_sha256'] and cp0['rng_tree_sha256']==op['rng_tree_sha256'] and m.pre.digest()==op['preprocessing_sha256'],'Actual inherited tensors/moments/RNG'))
            check(tag+'_original_decoder_point0_exact',lambda:need(np.array_equal(m.predict(qx,qids),pred) and np.array_equal(m.predict(qx,qids)[:,0],qx[:,22]),'Original decode and oldIron exact'))
            full=a.create(cfg).bind_ids(fids,qids);fullcp=d/(tag+'_full.pkl');full.advance(x,y,2,checkpoint_path=fullcp,identity=binding,warm_parent=parent)
            first=a.create(cfg).bind_ids(fids,qids);splitcp=d/(tag+'_split.pkl');first.advance(x,y,1,checkpoint_path=splitcp,identity=binding,warm_parent=parent)
            split=a.create(cfg).bind_ids(fids,qids);split.advance(x,y,2,checkpoint_path=splitcp,parent_checkpoint=splitcp,identity=binding,warm_parent=parent)
            pfull,psplit=pickle.loads(fullcp.read_bytes()),pickle.loads(splitcp.read_bytes())
            check(tag+'_2_vs_1_resume_1_exact',lambda:need(all(pfull[k]==psplit[k] for k in ('parameter_sha256','preprocessing_sha256','optimizer_tree_sha256','rng_tree_sha256')) and a.tree_hash(full.curves)==a.tree_hash(split.curves) and a.tree_hash(full.events)==a.tree_hash(split.events) and np.array_equal(full.predict(qx,qids),split.predict(qx,qids)),'Tensors/AdamW/moments/RNG/curves/events/pred exact'))
            check(tag+'_actual_counters_support_gradients',lambda:need(full.base_RNC_step==2 and full.additional_MAE_steps==2 and pfull['total_parameter_updates']==4 and a.optimizer_steps(pfull['optimizer'])['min']==a.optimizer_steps(pfull['optimizer'])['max']==4 and all(e['query_key_gradient_norm']>0 and e['support_key_gradient_norm']>0 for e in full.events),'No optimizer reset or detached support'))
            check(tag+'_save_load_exact',lambda:need(np.array_equal(pickle.loads(pickle.dumps(full,protocol=5)).predict(qx,qids),full.predict(qx,qids)),'Offline save inference exact'))
            check(tag+'_source_identity_fail_closed',lambda:rejects(lambda:a.create(cfg).bind_ids(fids,qids).advance(x,y,2,checkpoint_path=d/'bad.pkl',parent_checkpoint=fullcp,identity={'wrong':True},warm_parent=parent)))
            badx=x.copy();badx[0,0]+=.01
            check(tag+'_FIT_packet_fail_closed',lambda:rejects(lambda:a.create(cfg).bind_ids(fids,qids).advance(badx,y,2,parent_checkpoint=fullcp,identity=binding,warm_parent=parent)))
            check(tag+'_selection_truth_fail_closed',lambda:rejects(lambda:a.create(cfg).bind_ids(fids,qids).advance(x,y,2,selection=(qx,np.ones((len(qx),2))),identity=binding,warm_parent=parent)))
            models[tag]=full;episodes[tag]=full.events
        check('matched_once_permutation_Q32_RNG',lambda:need([e['query_ID_sha256'] for e in episodes['sampled96']]==[e['query_ID_sha256'] for e in episodes['all_fit_minus_Q32']] and models['sampled96'].curves[-1]['rng_tree_sha256']==models['all_fit_minus_Q32'].curves[-1]['rng_tree_sha256'],'Both support roles share real query/random schedule'))
        q=torch.randn(3,4,dtype=torch.float64);s=torch.randn(8,4,dtype=torch.float64);v=torch.randn(8,1,dtype=torch.float64,requires_grad=True)
        pred,w=literal_kernel(q,s,v);J=torch.autograd.functional.jacobian(lambda val:literal_kernel(q,s,val)[0],v).squeeze(1).squeeze(-1)
        check('literal_value_Jacobian_weights',lambda:need(torch.equal(J,w),'Labels enter literal value path without MLP'))
        mask=id_allowed_mask(np.array([1,2]),np.array([1,2,3,4]),np.array([1,2]))
        check('whole_Q_role_exclusion',lambda:need(np.array_equal(mask.numpy(),np.array([[False,False,True,True],[False,False,True,True]])),'AllQ32 removal, not selfonly'))
    receipt=dict(passed=True,checks=rows,count=len(rows),source_hashes={n:sha(BASE/n) for n in ('model.py','adapter.py','test_warm_adapter.py')},
        driver_identity=driver,elapsed_seconds=time.perf_counter()-started,official_data_read=False,query_labels_read=False,
        optimization_scope='synthetic only; real legacy pickle fixture2 RNC steps + eacharm full2 and split1+1',
        actual_FIT_optimizer_updates=0,canonical_model_byteexact=True)
    dump(BASE/'MODEL_TESTS.json',receipt);print(json.dumps(dict(passed=True,count=len(rows),elapsed_seconds=receipt['elapsed_seconds'],source_hashes=receipt['source_hashes'])))
if __name__=='__main__':
    if '--make-parent' in sys.argv:make_parent(sys.argv[sys.argv.index('--make-parent')+1])
    else:
        try:run()
        except Exception:
            dump(BASE/'MODEL_TESTS_FAILED.json',dict(passed=False,traceback=traceback.format_exc(),source_hashes={n:sha(BASE/n) for n in ('model.py','adapter.py','test_warm_adapter.py')}));raise
