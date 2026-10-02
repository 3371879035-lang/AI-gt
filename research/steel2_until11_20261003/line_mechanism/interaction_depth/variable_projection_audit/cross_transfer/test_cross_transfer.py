import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    gate=json.loads((HERE/'SOURCE_BINDINGS.json').read_text('utf-8'))['resource_gate']
    if not gate['passed']:
        (HERE/'TEST_REPORT.json').write_text(json.dumps({'status':'DEFERRED_RESOURCE','resource_gate':gate}));return
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import cross_transfer_cp as cp
    from bounded_lad import solve_bounded_lad
    tests=[]; rng=np.random.default_rng(73)
    D=np.c_[np.ones(24),rng.normal(size=(24,2))]; y=2*D[:,1]-.2*D[:,2]
    split=cp.split_fit(len(D),9); calls=[]
    def spy(d,t,budget,**kwargs):
        calls.append((d.copy(),t.copy())); return solve_bounded_lad(d,t,budget,**kwargs)
    h=cp.transfer_solve(D,y,.5,1.,split,solver=spy)
    for (d,t),ix in zip(calls,split):assert np.array_equal(t,y[ix]) and np.array_equal(d,D[ix])
    tests.append('each half-head solver receives only its own block targets')
    A,B=split
    direct=(abs(D[B]@h['beta_A']-y[B]).sum()+abs(D[A]@h['beta_B']-y[A]).sum())/len(D)
    assert abs(direct-h['objective'])<1e-12
    ht=cp.transfer_solve(D,y,.5,1.,split)
    assert ht['objective']==h['objective']
    tests.append('cross objective equals opposite-block predictions and actual two-head resolves')
    assert all(np.array_equal(a,b) for a,b in zip(split,cp.split_fit(len(D),9)))
    assert len(np.intersect1d(A,B))==0 and np.array_equal(np.sort(np.r_[A,B]),np.arange(len(D)))
    tests.append('seeded complementary split is deterministic and covers every fit row once')
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name,value in (('field_w',1.),('field_b',0.),('factor_w',0.),('factor_b',0.)):
                setattr(self,name,torch.nn.Parameter(torch.tensor(value,dtype=torch.float64)))
    class ToyModel:
        def __init__(self):self.net=Toy(); self.head=np.array([0.,.2]); self.config={'lp_time_limit':45.}
    original=cp.time_design
    def toy_design(net,tx):
        scale=net.field_w+net.field_b+net.factor_w+net.factor_b
        return torch.stack((torch.ones(len(tx),dtype=torch.float64),tx*scale),1)
    cp.time_design=toy_design
    try:
        tx=torch.tensor(np.linspace(-1,1,24),dtype=torch.float64); t=2*tx.numpy()
        model=ToyModel(); old={k:v.clone() for k,v in model.net.state_dict().items()}
        heads=cp.transfer_solve(toy_design(model.net,tx).detach().numpy(),t,.2,1.,split)
        after,diag=cp.attempt_step(model,tx,t,.2,1.,split,heads)
        assert diag['accepted'] and after['objective']<heads['objective']
        assert not all(torch.equal(old[k],v) for k,v in model.net.state_dict().items())
        tests.append('nonzero body step accepted only after real complementary-head resolves decrease transfer risk')
        rejected=ToyModel(); old={k:v.clone() for k,v in rejected.net.state_dict().items()}; oldhead=rejected.head.copy()
        _,rd=cp.attempt_step(rejected,tx,t,.2,1.,split,heads,proposal_sign=1.)
        assert not rd['accepted'] and len(rd['proposal_trials'])==3
        assert all(torch.equal(old[k],v) for k,v in rejected.net.state_dict().items()) and np.array_equal(oldhead,rejected.head)
        tests.append('three genuine increasing-risk proposals rejected; exact body/head restore')
    finally:cp.time_design=original
    cp.time_design=toy_design
    original_transfer=cp.transfer_solve
    original_full=cp.solve_bounded_lad
    try:
        for failure in ('proposal_two_head_LP','post_accept_full_head_LP'):
            broken=ToyModel()
            old={k:v.clone() for k,v in broken.net.state_dict().items()}
            oldhead=broken.head.copy()
            heads=original_transfer(toy_design(broken.net,tx).detach().numpy(),t,.2,1.,split)
            def fail(*args,**kwargs):raise RuntimeError('injected '+failure)
            if failure=='proposal_two_head_LP':cp.transfer_solve=fail
            else:cp.solve_bounded_lad=fail
            try:cp.attempt_step(broken,tx,t,.2,1.,split,heads)
            except RuntimeError as exc:assert 'injected' in str(exc)
            else:raise AssertionError('Expected injected LP failure')
            assert all(torch.equal(old[k],v) for k,v in broken.net.state_dict().items())
            assert np.array_equal(oldhead,broken.head)
            cp.transfer_solve=original_transfer;cp.solve_bounded_lad=original_full
        tests.append('injected proposal-LP and post-accept full-head-LP failures restore exact body/head')
    finally:
        cp.time_design=original;cp.transfer_solve=original_transfer;cp.solve_bounded_lad=original_full
    time_names=['total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','coke_rate']
    names=time_names+[f'synthetic_field_{i}' for i in range(12)]+['spout_no']
    x=rng.normal(size=(18,22)); x[:,-1]=np.arange(18)%2
    yy=np.c_[500+10*x[:,0],100+3*x[:,0]-.8*x[:,1]]
    parent=np.c_[np.full(18,501.),np.full(18,102.)]
    qx=x[:5].copy(); qp=parent[:5].copy(); qy=yy[:5].copy()
    one=cp.fit_predict({'arm':'cross_fixed'},x,yy,parent,qx,qp,names,19,selection_y=qy)
    two=cp.fit_predict({'arm':'cross_fixed'},x,yy,parent,qx,qp,names,19,selection_y=qy+np.array([0.,50.]))
    assert np.array_equal(one['train_prediction'][:,0],parent[:,0])
    for a,b in zip(one['curves'],two['curves']):
        for k in ('fit_time_wmape','cross_transfer_objective'):
            if k in a:assert a[k]==b[k]
    assert one['diagnostics']['warm_head_L1_budget']==two['diagnostics']['warm_head_L1_budget']
    assert one['diagnostics']['actual_steps_attempted']==0
    tests.append('query labels change only checkpoint selection; warm/budget/fit/cross solves unchanged; parent Iron retained')
    bodyone=cp.fit_predict({'arm':'cross_body'},x,yy,parent,qx,qp,names,19,selection_y=qy)
    bodytwo=cp.fit_predict({'arm':'cross_body'},x,yy,parent,qx,qp,names,19,selection_y=qy+np.array([0.,50.]))
    assert len(bodyone['curves'])==len(bodytwo['curves'])
    for a,b in zip(bodyone['curves'],bodytwo['curves']):
        assert {k:v for k,v in a.items() if k!='selection_time_wmape'}=={k:v for k,v in b.items() if k!='selection_time_wmape'}
    tests.append('cross_body query-label intervention leaves the entire fit/transfer/proposal trajectory unchanged')
    frozen={**cp.DEFAULTS,'arm':'cross_fixed','epochs':0}
    zero=cp.fit_predict({'arm':'cross_fixed'},x,yy,parent,qx,qp,names,19,selected_settings=frozen)
    model=zero['model']; tx=torch.from_numpy(model.prep.transform(x))
    with torch.no_grad():design=cp.time_design(model.net,tx).numpy()
    native=cp.native_head(model.net); target=(yy[:,1]-model.yc[1])/model.ys[1]; weight=model.ys[1]/yy[:,1].mean()
    b14=solve_bounded_lad(design,target,abs(native).sum(),weight=weight,time_limit=45.)
    assert np.array_equal(model.head,b14['beta'])
    assert np.array_equal(model.predict(qx,qp)[:,1],model.yc[1]+model.ys[1]*(cp.time_design(model.net,torch.from_numpy(model.prep.transform(qx))).detach().numpy()@b14['beta']))
    tests.append('zero body deployment exactly equals B14 same-design full bounded head')
    import profiled_cp_lad as b14mod
    baseline=b14mod.fit_predict({'arm':'profile_head'},x,yy,parent,qx,qp,names,19,
        selected_settings={**b14mod.DEFAULTS,'arm':'profile_head','epochs':0})
    assert np.array_equal(baseline['prediction'],zero['prediction'])
    tests.append('independent B14 fit_predict zero-budget replay bitwise equals cross_fixed full-head deployment')
    bodysettings={**cp.DEFAULTS,'epochs':2}
    refit=cp.fit_predict({},x,yy,parent,qx,qp,names,19,selected_settings=bodysettings)
    assert refit['diagnostics']['requested_step_budget']==2
    assert 0<=refit['diagnostics']['actual_steps_accepted']<=refit['diagnostics']['actual_steps_attempted']<=2
    assert not any('selection_time_wmape' in row for row in refit['curves'])
    for row in refit['curves']:
        if row.get('accepted'):assert row['cross_transfer_after']<row['cross_transfer_before']-1e-8
    for row in refit['curves']:
        json.dumps(row,allow_nan=False) # certificates/curves contain no numpy row arrays
    tests.append('fresh synthetic refit replays selected budget; actual attempted/accepted and stagnation logged; no query labels')
    model=refit['model']
    before=model.predict(qx,qp)
    with torch.no_grad():model.net.field_w[1].add_(.01)
    assert not np.array_equal(before[:,1],model.predict(qx,qp)[:,1])
    model.save(HERE/'SYNTHETIC_MODEL.pt'); np.savez(HERE/'SYNTHETIC_QUERY.npz',x=qx,parent=qp)
    code="import numpy as np; from profiled_cp_lad import ProfiledCPModel; m=ProfiledCPModel.load('SYNTHETIC_MODEL.pt'); q=np.load('SYNTHETIC_QUERY.npz'); np.save('SYNTHETIC_COLD_PRED.npy',m.predict(q['x'],q['parent']))"
    subprocess.run([sys.executable,'-B','-c',code],cwd=HERE,check=True,env=os.environ.copy())
    cold=np.load(HERE/'SYNTHETIC_COLD_PRED.npy'); assert np.array_equal(cold,model.predict(qx,qp))
    tests.append('controlled nonzero CP-body perturbation cold process save/load bitwise; actual accepted-step serving remains worker gate')
    # No row arrays in permanent audit artifacts; synthetic runtime fixtures removed.
    for name in ('SYNTHETIC_MODEL.pt','SYNTHETIC_QUERY.npz','SYNTHETIC_COLD_PRED.npy'):(HERE/name).unlink()
    report={'status':'PASS_SYNTHETIC_ONLY','contracts':tests,'tests_passed':len(tests),'resource_gate':gate,
            'real_data_read':False,'worker_started':False,'formal_training':False,
            'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}}
    (HERE/'TEST_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({'status':report['status'],'tests_passed':len(tests)}))
if __name__=='__main__':main()
