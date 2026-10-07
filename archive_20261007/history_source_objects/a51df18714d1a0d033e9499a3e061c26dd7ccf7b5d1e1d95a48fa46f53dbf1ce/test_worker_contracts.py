"""Pure synthetic worker contracts; no datasets/checkpoints/real targets loaded."""
import os,sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import json, pathlib, tempfile, types
import numpy as np
import torch
import bilevel_service_model as m
from implicit_transfer import solve_exact_cross_risk
from test_d1_synthetic import surrogate_fixture,memory_gate

torch.set_num_threads(1)

def run():
    memory_gate();theta,split=surrogate_fixture()
    expected=solve_exact_cross_risk(theta,split);actual=m.exact_cross_numeric(theta,split)
    assert abs(expected['exact_cross_risk']-actual['exact_cross_risk'])<1e-12
    beta_error=max(float((a-b).abs().max()) for a,b in zip(expected['betas'],actual['betas']));assert beta_error<1e-10
    checked=[]
    original=split['view']
    def checked_view(t,x):
        checked.append((len(x),torch.is_grad_enabled()));assert len(x)<=16 and not torch.is_grad_enabled()
        return original(t,x)
    m.exact_cross_numeric(theta,{**split,'view':checked_view})
    rows=list(range(11));X=np.array([[i%3] for i in rows],float)
    partition=m.partition_C(rows,rows,X,['spout_no'],'dev0','selection')
    assert partition==m.partition_C(rows[::-1],rows,X,['spout_no'],'dev0','selection')
    assert set(partition['C1'])|set(partition['C2'])==set(rows)
    assert all(abs(c['C1']-c['C2'])<=1 for c in partition['category_counts'])
    original_hash=m.state_hash(theta);changed=m.clone(theta);changed[next(iter(changed))].data.add_(1e-6)
    assert original_hash!=m.state_hash(changed)
    class Stage:
        def __init__(self):
            self.names=['x'];self.binding={};self.reference_binding={};self.worlds=[]
            self.view=types.SimpleNamespace(normalization={'rms':torch.ones((3,32)),'mean_time':100.})
        def predict(self,t,b,x,chunk):return np.c_[np.ones(len(x))*50,np.ones(len(x))*100+float(next(iter(t.values())).detach().sum())+float(b.sum())]
        def teacher_hash_backstop(self):pass
    stage=Stage();model=m.Model(stage,theta,torch.ones(96)*.001,'full_implicit_body');query=np.zeros((3,1))
    before=model.predict(query);next(iter(theta.values())).data.add_(1.)
    assert np.array_equal(before,model.predict(query)) # candidate snapshot owns BODY
    original_bound=m.BoundStage;original_p1=m.p1_module
    m.BoundStage=lambda *args:Stage()
    m.p1_module=lambda:types.SimpleNamespace(pt=types.SimpleNamespace(ParentTangentModel=lambda **p:None),Baseline=lambda *a:None)
    path=m.STORE/'SYNTHETIC_MODEL_CONTRACT.pt'
    try:
        model.save(path);loaded=m.Model.load(path)
        assert np.array_equal(before,loaded.predict(query))
        try:model.save(m.ROOT.parent/'FORBIDDEN_D1.pt')
        except ValueError:pass
        else:raise AssertionError('outside save accepted')
    finally:
        m.BoundStage=original_bound;m.p1_module=original_p1
        if path.exists():path.unlink()
    result=dict(status='PASS_SYNTHETIC_WORKER_CONTRACTS_NO_ACTUAL_LOAD',exact_cross_chunk_risk_error=abs(expected['exact_cross_risk']-actual['exact_cross_risk']),exact_beta_max_abs=beta_error,
                exact_geometry_all_no_grad=True,maximum_geometry_rows=max(n for n,g in checked),partition_order_invariant=True,partition_nominal_balance=True,
                mutable_theta_cache_key_changes=True,candidate_BODY_private_copy=True,synthetic_save_load_bitwise=True,outside_save_rejected=True,
                real_data_loaded=False,real_teachers_loaded=False)
    (m.STORE/'WORKER_SYNTHETIC_CONTRACT_REPORT.json').write_text(json.dumps(result,indent=2)+'\n','utf-8');print(json.dumps(result))
if __name__=='__main__':run()
