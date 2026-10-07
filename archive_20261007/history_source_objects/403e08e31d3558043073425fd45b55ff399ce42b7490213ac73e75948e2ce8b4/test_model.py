"""Synthetic role, equation and exact paired training-state checks."""
from pathlib import Path
import copy,hashlib,json,pickle,tempfile,time,traceback
import numpy as np
import torch
import adapter as a
from model import state_hash,literal_kernel
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def run():
    import psutil
    p=psutil.Process();ident=dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline());dump(BASE/'MODEL_TEST_DRIVER.json',dict(identity=ident,source_sha256=sha(__file__)))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);started=time.perf_counter();checks=[]
    def check(name,v):
        if not v:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    rng=np.random.default_rng(913);n=321;x=np.empty((n,24));x[:,:21]=rng.normal(size=(n,21));x[:,21]=np.arange(n)%2+1;x[:,22]=100+rng.random(n);x[:,23]=np.nan
    y=np.c_[100+rng.random(n),20+2*np.sin(x[:,0])+rng.random(n)];ids=np.arange(n)+70000;qids=np.arange(11)+90000;qx=x[:11].copy();qx[:,0]+=.032
    cfg=a.configs()[0];binding=dict(synthetic=True,config=cfg,source_hashes={n:sha(BASE/n) for n in ('model.py','canonical_adapter.py','adapter.py','common.py')})
    ix,ex,drop=a.partition(ids,20261003)
    check('real_ID_equal_roles_and_unused_odd',len(ix)==len(ex)==160 and len(drop)==1 and not set(ids[ix])&set(ids[ex]) and len(set(ids[ix])|set(ids[ex])|set(ids[drop]))==321)
    with tempfile.TemporaryDirectory(prefix='RNC_role_toy_') as td:
        d=Path(td);zero=a.create(cfg).bind_ids(ids,qids);zero.advance(x,y,0,checkpoint_path=d/'zero.pkl',identity=binding)
        check('two_cold_encoders_own_statistics_only',all(np.array_equal(m.unit,y[role].mean(0)) and m.pre.digest()==a.canonical.Preprocessor().fit(x[role]).digest() for m,role in zip(zero.encoders,zero.role_indices)))
        check('not_old_label_seen_parent',zero.completed_steps==0 and all(m.completed_steps==0 and not p['optimizer']['state'] for m,p in zip(zero.encoders,zero.branch_packets)))
        out=zero.predict_branches(qx,qids);self_expected=.5*zero.encoders[0].predict(qx,qids)+.5*zero.encoders[1].predict(qx,qids)
        check('self_original_canonical_decoder_bitexact',np.array_equal(out['self'],self_expected))
        explicit=[]
        for b in (0,1):
            m=zero.encoders[b];bank=zero.role_indices[1-b];bank=bank[np.argsort(ids[bank],kind='stable')];z,c=m.pre.transform(x[bank]);qz,qc=m.pre.transform(qx)
            with torch.no_grad():
                key=torch.cat([m.net.encode(z[i:i+128],c[i:i+128]) for i in range(0,len(bank),128)]);qk=m.net.encode(qz,qc);v,_=literal_kernel(qk,key,torch.tensor(y[bank,1:2]/m.unit[1],dtype=torch.float32));explicit.append(v.numpy()[:,0]*m.unit[1])
        check('opposite_values_use_encoder_own_unit',np.array_equal(out['disjoint'][:,1],.5*explicit[0]+.5*explicit[1]))
        full=a.create(cfg).bind_ids(ids,qids);full.advance(x,y,2,checkpoint_path=d/'full.pkl',identity=binding)
        split=a.create(cfg).bind_ids(ids,qids);split.advance(x,y,1,checkpoint_path=d/'split.pkl',identity=binding)
        resumed=a.create(cfg).bind_ids(ids,qids);resumed.advance(x,y,2,parent_checkpoint=d/'split.pkl',checkpoint_path=d/'split.pkl',identity=binding)
        check('paired_2_vs_1_resume_1_states_exact',full.state_summary()==resumed.state_summary() and a.tree_hash(full.events)==a.tree_hash(resumed.events) and a.tree_hash(full.curves[-1])==a.tree_hash(resumed.curves[-1]))
        check('paired_actual_optimizer_steps',full.completed_steps==2 and full.total_optimizer_updates==4 and all({int(s['step'].item()) for s in p['optimizer']['state'].values()}=={2} for p in full.branch_packets))
        check('two_branches_save_inference_exact',all(np.array_equal(full.predict_branches(qx,qids)[k],pickle.loads(pickle.dumps(full,protocol=5)).predict_branches(qx,qids)[k]) for k in ('self','disjoint')))
        check('oldIron_and_absent_Timeparent',all(np.array_equal(v[:,0],qx[:,22]) for v in full.predict_branches(qx,qids).values()))
        mutated=y.copy();mutated[ex,1]+=5;other=a.create(cfg).bind_ids(ids,qids);other.advance(x,mutated,2,checkpoint_path=d/'changed_E.pkl',identity=binding)
        check('E_label_perturbation_no_A_encoder_state_effect',state_hash(full.encoders[0].net.state_dict())==state_hash(other.encoders[0].net.state_dict()) and full.branch_packets[0]['optimizer_tree_sha256']==other.branch_packets[0]['optimizer_tree_sha256'] and full.branch_packets[0]['rng_tree_sha256']==other.branch_packets[0]['rng_tree_sha256'] and full.encoders[0].pre.digest()==other.encoders[0].pre.digest() and np.array_equal(full.encoders[0].unit,other.encoders[0].unit))
        check('E_labels_move_A_literal_response',not np.array_equal(full._values(0,qx,qids,1),other._values(0,qx,qids,1)))
        unused=y.copy();unused[drop]*=4;u=a.create(cfg).bind_ids(ids,qids);u.advance(x,unused,2,checkpoint_path=d/'unused.pkl',identity=binding)
        check('unused_label_absent_both_encoders_decoders_and_FIT_metric',full.state_summary()==u.state_summary() and full.curves[-1]['training_metric_rows']==320 and full.curves[-1]['unused_rows_in_training_metric'] is False and full.curves[-1]['training']==u.curves[-1]['training'] and all(np.array_equal(full.predict_branches(qx,qids)[k],u.predict_branches(qx,qids)[k]) for k in ('self','disjoint')))
        check('literal_function_constant_response',all(np.isfinite(v).all() for v in full.predict_branches(qx,qids).values()))
        for name,kwargs in [('own_querytruth',dict(selection=(qx,np.ones((len(qx),2))))),('wrong_identity',dict(parent_checkpoint=d/'full.pkl',identity={'wrong':True}))]:
            kw=dict(identity=binding);kw.update(kwargs)
            try:a.create(cfg).bind_ids(ids,qids).advance(x,y,2,**kw)
            except ValueError:checks.append(dict(name=name+'_fail_closed',passed=True))
            else:raise AssertionError('Expectedfailclosed '+name)
    r=dict(passed=True,count=len(checks),checks=checks,driver_identity=ident,elapsed_seconds=time.perf_counter()-started,source_hashes={n:sha(BASE/n) for n in ('model.py','canonical_adapter.py','adapter.py','common.py','test_model.py')},actual_FIT_optimizer_updates=0,query_truth_read=False,only_synthetic_data=True,full_trajectory_rebuild=False,known_V36_label_role_transfer_not_new_algorithm=True)
    dump(BASE/'MODEL_TESTS.json',r);print(json.dumps(dict(passed=True,count=len(checks),elapsed_seconds=r['elapsed_seconds'],source_hashes=r['source_hashes'])))
if __name__=='__main__':
    try:run()
    except Exception:dump(BASE/'MODEL_TESTS_FAILED.json',dict(passed=False,traceback=traceback.format_exc()));raise
