"""Mathematical, isolation, exact-control and continuation tests; short only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,json,pickle,tempfile,time
from pathlib import Path
import numpy as np
import torch
from common import read,write,sha,metric
from recovery_model import Model,configs,main_state_hash
from deep_model import Model as OriginalModel
from column_runtime import state_hash
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent

def fixture():
    # More than64 rows are necessary because the original FIT diagnostic
    # excludes an entire64-row chunk, not just the query being predicted.
    rng=np.random.default_rng(2203);x=np.column_stack([rng.normal(size=(96,21)),rng.integers(1,3,size=96),rng.uniform(5,7,size=96),rng.uniform(40,60,size=96)])
    y=np.column_stack([x[:,22]+rng.normal(scale=.15,size=96),x[:,23]+1.8*x[:,0]-1.1*x[:,2]+rng.normal(scale=.25,size=96)])
    return x,y,np.arange(100,196),np.arange(900,904)
def cfg(base,budget=4):
    c=dict(base);c.update(max_steps=budget,checkpoints=list(range(budget+1)),context_size=8,query_batch=4,evaluation_panels=2);return c
def construct(c,x,y,f,q,seed=20261002):
    m=Model(c);m.bind_ids(f,q);m.initialize(x,y,seed);return m
def equal_tree(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b
def run():
    started=time.time();checks=[];x,y,f,q=fixture();allcfg=configs()
    def passed(name,**detail):checks.append(dict(name=name,passed=True,**detail))
    a=[construct(cfg(c),x,y,f,q) for c in allcfg]
    mains=[main_state_hash(m.net) for m in a];assert len(set(mains))==1
    branches=[state_hash(m.net.query_bypass.state_dict()) for m in a];assert len(set(branches))==1
    original=OriginalModel(cfg(allcfg[0]));original.bind_ids(f,q);original.initialize(x,y,20261002)
    assert mains[0]==state_hash(original.net.state_dict())
    assert len({sum(p.numel() for p in m.net.parameters()) for m in a})==1
    passed('original_main_first_exact_all_four_same_allocation_initialization',main_sha256=mains[0],branch_sha256=branches[0],allocated_parameters=sum(p.numel() for p in a[0].net.parameters()),inactive_not_equal_active_capacity=True)
    query=np.arange(4);support=np.arange(4,12)
    for m in a:
        m.net.eval()
        with torch.no_grad():v,aux,diag=m.episode(query,support)
        assert torch.equal(v,torch.zeros_like(v)) and np.array_equal(m.decode(x[query],v.numpy()),x[query,22:24])
        assert set(m.memory_ids[query]).isdisjoint(set(m.memory_ids[support]))
    passed('zero_readout_preserves_initial_complete_parent_and_oldIron_all_four')
    off=a[0];off.net.train();v,aux,_=off.episode(query,support);loss=(v-off.training_target[query]).abs().mean()+.01*aux;loss.backward()
    assert all(p.grad is None for p in off.net.query_bypass.parameters())
    enabled=a[1];enabled.net.train();v,aux,_=enabled.episode(query,support);loss=(v-enabled.training_target[query]).abs().mean()+.01*aux;loss.backward()
    assert enabled.net.query_bypass[-1].weight.grad.abs().sum()>0
    passed('disabled_branch_unused_gradient_and_enabled_readout_target_gradient')
    for m,c in zip(a,allcfg):
        expected=m.training_target if c['support_residual'] else torch.tensor((m.memory_y[:,1:2]-m.baseline[1])/m.unit[1],dtype=torch.float32)
        assert torch.equal(m.memory_target,expected)
        assert torch.equal(m.training_target,torch.tensor((m.memory_y[:,1:2]-m.memory_x[:,23:24])/m.unit[1],dtype=torch.float32))
    passed('support_role_only_factor_and_unchanged_lawful_OOF_target_units')
    for m in a:
        m.net.eval();alter=x[query].copy();alter[:,22:24]=np.nan
        with torch.no_grad():u=m.raw_query(x[query],f[query]);z=m.raw_query(alter,f[query])
        assert torch.equal(u,z)
        for panel in m.panel_indices(f[query]):assert set(m.memory_ids[panel]).isdisjoint(set(f[query]))
        with torch.no_grad():single=m.raw_query(x[query[:1]],f[query])
        assert torch.allclose(single,u[:1],atol=1e-7,rtol=1e-6)
    passed('parentNaNslots_physically_absent_from_raw_predictor_fullID_exclusion_querygroup')
    try:
        bad=Model(cfg(allcfg[0]));bad.bind_ids(f,f[:4]);raise AssertionError('Self ID accepted')
    except ValueError:pass
    try:
        bad=Model(cfg(allcfg[0]));bad.bind_ids(f,q);bad.advance(x,y,1,selection=(x[:4],y[:4]),fixed=True);raise AssertionError('Truth accepted')
    except ValueError:pass
    passed('selfID_and_model_optimizer_querytruth_failclosed')
    # Exact original control numerical trajectory, independently run only4 tiny updates.
    old=OriginalModel(cfg(allcfg[0]));old.bind_ids(f,q);old.advance(x,y,4,fixed=True,seed=20261002)
    off=Model(cfg(allcfg[0]));off.bind_ids(f,q);off.advance(x,y,4,fixed=True,seed=20261002)
    assert state_hash(old.net.state_dict())==main_state_hash(off.net)
    for oe,ne in zip(old.events,off.events):
        for key,value in oe.items():assert equal_tree(value,ne[key]),key
    for oc,nc in zip(old.curves,off.curves):
        for key,value in oc.items():
            if key in ('initial_parameter_sha256','actual_parameter_sha256'):continue
            assert equal_tree(value,nc[key]),key
    passed('off_branch_four_step_original_numeric_events_curves_parameters_bitexact',new_source_hashes_differ=True)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='engineering_') as td:
        td=Path(td);identity=dict(tiny_only=True)
        for conf in allcfg[1:]:
            conf=cfg(conf);full=Model(conf);full.bind_ids(f,q);full.advance(x,y,4,fixed=True,seed=20261002,checkpoint_path=td/'full.pkl',identity=identity)
            part=Model(conf);part.bind_ids(f,q);part.advance(x,y,2,fixed=True,seed=20261002,checkpoint_path=td/'part.pkl',identity=identity)
            resumed=Model(conf);resumed.bind_ids(f,q);resumed.advance(x,y,4,fixed=True,seed=20261002,checkpoint_path=td/'resume.pkl',parent_checkpoint=td/'part.pkl',identity=identity)
            pf=pickle.loads((td/'full.pkl').read_bytes());pr=pickle.loads((td/'resume.pkl').read_bytes())
            for key in ('optimizer','numpy_rng','torch_rng','completed_steps','latest_parameter_sha256','selected_parameter_sha256'):assert equal_tree(pf[key],pr[key]),key
            assert full.events==resumed.events and full.curves==resumed.curves
            assert np.array_equal(full.predict(x[:4]),resumed.predict(x[:4]))
            saved=pickle.loads(pickle.dumps(full,protocol=5));assert np.array_equal(saved.predict(x[:4]),full.predict(x[:4]))
        passed('all_three_new_arms_full4_equals_2plus_resume2_optimizer_RNG_events_tensors_save_load_exact')
    # Query labels are never accepted by model, and support changes are confined
    # to supplied FIT labels. Nonzero target head ensures a meaningful probe.
    probe=construct(cfg(allcfg[3]),x,y,f,q)
    with torch.no_grad():probe.net.head[-1].weight.fill_(.03)
    probe.net.eval();sy=probe.memory_target[support]
    with torch.no_grad():
        v=probe.net(probe.memory_z[query],probe.memory_cat[query],probe.memory_z[support],probe.memory_cat[support],sy,'row_only')[0]
        vp=probe.net(probe.memory_z[query],probe.memory_cat[query],probe.memory_z[support],probe.memory_cat[support],sy.flip(0),'row_only')[0]
    assert torch.max(torch.abs(v-vp))>0
    passed('actual_support_label_association_forward_probe_changes_output',max_change=float((v-vp).abs().max()),not_performance_evidence=True)
    # Actual FIT short control and actual immutable checkpoint original forward.
    actual=[]
    sess=read(BASE/'deep_transformer/SESSION.json')
    for fold in ('dev0','dev1','dev2'):
        dp=Path(sess['plans'][fold]['inner']);assert sha(dp)==sess['plans'][fold]['inner_sha256']
        npz=np.load(dp,allow_pickle=False)
        # No selection or outer truth is read in these engineering checks.
        xx,yy,ff,qq=npz['fit_x'],npz['fit_y'],npz['fit_ids'],npz['query_ids']
        co=dict(allcfg[0]);co.update(max_steps=2,checkpoints=[0,1,2])
        om=OriginalModel(co);om.bind_ids(ff,qq);om.advance(xx,yy,2,fixed=True,seed=20261002)
        rm=Model(co);rm.bind_ids(ff,qq);rm.advance(xx,yy,2,fixed=True,seed=20261002)
        assert state_hash(om.net.state_dict())==main_state_hash(rm.net)
        for o,n in zip(om.events,rm.events):
            for k,v in o.items():assert equal_tree(v,n[k]),k
        rp=BASE/'orchestration/deep_run/results'/f'inner_D_time_row_only_{fold}__to14336'
        rr=read(rp/'RESULT.json');assert sha(rp/'checkpoint.pkl')==rr['checkpoint_sha256']
        packet=pickle.loads((rp/'checkpoint.pkl').read_bytes());pm=packet['model'];pm.net.eval()
        before=state_hash(pm.net.state_dict());qx=pm.memory_z[:32];qc=pm.memory_cat[:32];sx=pm.memory_z[32:128];sc=pm.memory_cat[32:128];sy=pm.memory_target[32:128]
        with torch.no_grad():ov=pm.net(qx,qc,sx,sc,sy,'row_only')[0]
        mutated=copy.deepcopy(pm.net);mutated.__class__=rm.net.__class__;mutated.install_recovery(len(pm.pre.categories),False)
        with torch.no_grad():nv=mutated(qx,qc,sx,sc,sy,'row_only')[0]
        assert torch.equal(ov,nv) and main_state_hash(mutated)==before
        actual.append(dict(fold=fold,data_sha256=sha(dp),old_checkpoint_sha256=rr['checkpoint_sha256'],two_actual_FIT_updates_main_params_events_exact=True,old14336_forward_bitexact=True))
    passed('three_actual_FIT_short_trajectory_and_old14336_immutable_forward_exact',records=actual)
    results=dict(status='passed',check_count=len(checks),checks=checks,official_training_updates=12,synthetic_updates=32,outer_truth_read=False,selection_truth_read=False,full_training_started=False,elapsed_seconds=time.time()-started,sources={n:sha(ROOT/n) for n in ('common.py','column_runtime.py','deep_model.py','recovery_model.py','worker.py','tests.py')})
    write(ROOT/'TESTS.json',results);print(json.dumps(dict(status='passed',check_count=len(checks),elapsed_seconds=results['elapsed_seconds']),ensure_ascii=False),flush=True)
if __name__=='__main__':run()
