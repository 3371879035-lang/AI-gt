import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import copy,json,pickle,tempfile,unittest,hashlib
import numpy as np
import torch
from association_model import create,configs,derangement,risk_terms,tree_hash,SCHEMA
from recovery_model import Model as OldModel,main_state_hash
from column_runtime import state_hash

def fixture():
    rng=np.random.default_rng(826);n=72;x=rng.normal(size=(n,24));x[:,21]=np.resize([1.,2.],n)
    y=np.column_stack([120+2*x[:,0],90+3*x[:,1]+2*x[:,2]*x[:,3]])
    x[:,22]=y[:,0]+rng.normal(size=n);x[:,23]=y[:,1]+rng.normal(size=n)*3
    fit_ids=np.arange(101,101+n)[::-1].copy();q=x[:7].copy();q[:,23]+=1
    return x,y,fit_ids,q,np.arange(1001,1008)

def small_config(risk='margin_association'):
    c=next(x for x in configs() if x['association_risk']==risk);c=copy.deepcopy(c)
    c.update(max_steps=4,checkpoints=[0,2,4],context_size=12,query_batch=8)
    return c

def model(c=None):
    x,y,ids,q,qids=fixture();m=create(c or small_config());m.bind_ids(ids,qids);return m,x,y,q

class NecessaryChecks(unittest.TestCase):
    def test_active_hinge_formula_and_gradients(self):
        a=torch.tensor([[2.],[4.]],dtype=torch.float64,requires_grad=True);b=torch.tensor([[1.],[3.]],dtype=torch.float64,requires_grad=True);t=torch.zeros_like(a)
        loss,right,bad,hinge=risk_terms(a,b,t);self.assertAlmostEqual(float(loss),3.1001)
        loss.backward();torch.testing.assert_close(a.grad,torch.full_like(a,.55),rtol=0,atol=1e-15);torch.testing.assert_close(b.grad,torch.full_like(b,-.05),rtol=0,atol=1e-15)
    def test_inactive_and_zero_margin_boundary_subgradient(self):
        a=torch.tensor([[1.]],requires_grad=True);b=torch.tensor([[2.]],requires_grad=True);loss,_,_,h=risk_terms(a,b,torch.zeros_like(a));self.assertEqual(float(h),0);loss.backward();self.assertEqual(float(a.grad),1);self.assertEqual(float(b.grad),0)
        # The declared margin stays positive: no implicit epsilon/risk relaxation.
        with self.assertRaises(ValueError):risk_terms(a,b,torch.zeros_like(a),margin=0)
    def test_gradcheck_and_wrong_branch_gaming_is_explicit(self):
        a=torch.tensor([[1.7],[2.3]],dtype=torch.float64,requires_grad=True);b=torch.tensor([[1.2],[1.8]],dtype=torch.float64,requires_grad=True);t=torch.zeros_like(a)
        self.assertTrue(torch.autograd.gradcheck(lambda p,q:risk_terms(p,q,t)[0],(a,b),eps=1e-6,atol=1e-8))
        # Keeping correct error fixed and increasing wrong error can reduce this
        # loss. The test records the failure mode instead of claiming otherwise.
        self.assertGreater(float(risk_terms(t,t,t)[0]),float(risk_terms(t,t+.002,t)[0]))
    def test_deranged_actual_associations_and_duplicate_labels(self):
        for n in (2,3,12,96):
            for step in (1,2,17,32768):
                p=derangement(n,step);self.assertEqual(sorted(p.tolist()),list(range(n)));self.assertTrue((p!=torch.arange(n)).all())
        with self.assertRaises(ValueError):derangement(1,1)
        p=derangement(4,1);labels=torch.ones(4,1);torch.testing.assert_close(labels[p],labels,rtol=0,atol=0)
    def test_same_net_init_and_initial_T2_formula(self):
        a,x,y,q=model(small_config('ordinary_two_forward'));b,_,_,_=model();a.initialize(x,y,13);b.initialize(x,y,13)
        self.assertEqual(state_hash(a.net.state_dict()),state_hash(b.net.state_dict()));np.testing.assert_array_equal(a.predict(q),q[:,22:24]);np.testing.assert_array_equal(b.predict(q),q[:,22:24])
        self.assertFalse(any(n.startswith('query_bypass') and p.grad is not None for n,p in a.net.named_parameters()))
    def test_joint_support_permutation_invariance_and_wrong_association_effect(self):
        m,x,y,q=model();m.initialize(x,y,13)
        with torch.no_grad():m.net.head[-1].weight.copy_(torch.linspace(-.05,.05,128).reshape(1,128))
        m.net.eval();qi=np.arange(8);si=np.arange(8,20);p=derangement(12,1)
        qz,qc=m.memory_z[qi],m.memory_cat[qi];sz,sc,sy=m.memory_z[si],m.memory_cat[si],m.memory_target[si]
        with torch.no_grad():
            a=m.net(qz,qc,sz,sc,sy,'row_only')[0];b=m.net(qz,qc,sz[p],sc[p],sy[p],'row_only')[0];w=m.net(qz,qc,sz,sc,sy[p],'row_only')[0]
        torch.testing.assert_close(a,b,rtol=0,atol=2e-6);self.assertGreater(float((a-w).abs().max()),1e-8)
    def test_role_rejection_and_physical_no_selection_api(self):
        m,x,y,q=model();m.initialize(x,y,13)
        with self.assertRaises(ValueError):m.paired_episode(np.arange(8),np.arange(4,16),1)
        with self.assertRaises(ValueError):m.record(0,(q,np.ones((7,2))),True)
        with self.assertRaises(ValueError):m.advance(x,y,2,selection=(q,np.ones((7,2))))
        with self.assertRaises(ValueError):m.bind_ids(m.fit_ids,m.fit_ids[:7])
    def test_target_role_FIT_only_same_unit_and_no_parent_in_feature_encoder(self):
        m,x,y,q=model();m.initialize(x,y,13);order=np.argsort(m.fit_ids,kind='stable');target=(y[order,1:2]-x[order,23:24])/y[:,1].mean()
        np.testing.assert_array_equal(m.memory_target.numpy(),target.astype('float32'));np.testing.assert_array_equal(m.training_target.numpy(),target.astype('float32'))
        altered=q.copy();altered[:,22:24]*=2
        a=m.pre.transform(q);b=m.pre.transform(altered);torch.testing.assert_close(a[0],b[0],rtol=0,atol=0);torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)
    def test_ordinary_twoforward_main_trajectory_old_source_bitexact(self):
        c=small_config('ordinary_two_forward');m,x,y,q=model(c);old=OldModel(c);old.bind_ids(m.fit_ids,m.query_ids)
        m.advance(x,y,4,seed=13);old.advance(x,y,4,seed=13)
        self.assertEqual(state_hash(m.net.state_dict()),state_hash(old.net.state_dict()));np.testing.assert_array_equal(m.predict(q),old.predict(q))
        for a,b in zip(m.events,old.events):
            for k in ('FIT_loss','FIT_MAE','auxiliary','query_ID_sha256','support_ID_sha256','row_attention_gradient_norm','feature_attention_gradient_norm'):self.assertEqual(a[k],b[k])
    def test_continuation_AdamW_RNG_tensors_events_and_curves_exact(self):
        for risk in ('ordinary_two_forward','margin_association'):
            c=small_config(risk);one,x,y,q=model(c);cut,_,_,_=model(c);bind=dict(source='tiny',config=c,seed=13)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td);one.advance(x,y,4,seed=13,identity=bind,checkpoint_path=p/'one.pkl');cut.advance(x,y,2,seed=13,identity=bind,checkpoint_path=p/'cut.pkl')
                resumed,_,_,_=model(c);resumed.advance(x,y,4,seed=13,identity=bind,parent_checkpoint=p/'cut.pkl',checkpoint_path=p/'resumed.pkl')
                a=pickle.loads((p/'one.pkl').read_bytes());b=pickle.loads((p/'resumed.pkl').read_bytes())
                self.assertEqual(a['schema'],SCHEMA);self.assertEqual(a['latest_parameter_sha256'],b['latest_parameter_sha256']);self.assertEqual(a['optimizer_tree_sha256'],b['optimizer_tree_sha256']);self.assertEqual(a['rng_tree_sha256'],b['rng_tree_sha256'])
                self.assertEqual(one.events,resumed.events);self.assertEqual(one.curves,resumed.curves);np.testing.assert_array_equal(one.predict(q),resumed.predict(q))
    def test_resume_refuses_changed_roles_objective_optimizer(self):
        m,x,y,q=model();c=m.config
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'c.pkl';m.advance(x,y,2,seed=13,identity='identity',checkpoint_path=p);packet=pickle.loads(p.read_bytes());packet['optimizer']['param_groups'][0]['lr']=.1;p.write_bytes(pickle.dumps(packet,protocol=5))
            n,_,_,_=model(c)
            with self.assertRaises(ValueError):n.advance(x,y,4,seed=13,identity='identity',parent_checkpoint=p)
    def test_query_group_save_load_oldIron_and_parameters_unchanged(self):
        m,x,y,q=model();m.advance(x,y,4,seed=13);before=state_hash(m.net.state_dict());a=m.predict(q);b=m.predict(q[:1]);np.testing.assert_allclose(a[:1],b,rtol=1e-7,atol=1e-5);np.testing.assert_array_equal(a[:,0],q[:,22]);np.testing.assert_array_equal(pickle.loads(pickle.dumps(m,protocol=5)).predict(q),a);self.assertEqual(before,state_hash(m.net.state_dict()))
    def test_model_gradient_and_correct_branch_only_evaluation(self):
        m,x,y,q=model();m.initialize(x,y,13);m.net.train();loss,right,aux,diag,d=m.paired_episode(np.arange(8),np.arange(8,20),1);loss.backward()
        self.assertEqual(d['forward_count'],2);self.assertTrue(d['wrong_branch_gradient_enabled']);self.assertGreater(float(m.net.head[-1].weight.grad.norm()),0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.net.parameters()));self.assertTrue(all(p.grad is None for p in m.net.query_bypass.parameters()))
        m.record(0);self.assertTrue(m.curves[-1]['only_correct_branch_used_for_inference']);self.assertTrue(m.curves[-1]['margin_loss_not_external_reward'])
    def test_source_fixed_constants_and_nonfinite_failclosed(self):
        c=small_config();c['association_beta']=.2;m,x,y,q=model(c)
        with self.assertRaises(ValueError):m.initialize(x,y,13)
        with self.assertRaises(ValueError):risk_terms(torch.tensor([[float('nan')]]),torch.zeros(1,1),torch.zeros(1,1))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(NecessaryChecks);result=unittest.TextTestRunner(verbosity=2).run(suite)
    names=('association_model.py','worker.py','common.py','column_runtime.py','deep_model.py','recovery_model.py','resource_gate.py')
    root=Path(__file__).resolve().parent
    receipt=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        sources={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names},fixed_beta=.1,fixed_margin=.001,
        official_FIT_read=False,query_or_outer_truth_read=False,only_tiny_synthetic_engineering_optimization=True,new_long_training_started=False,
        optimizer_RNG_resume_exact=True if result.wasSuccessful() else None,ordinary_old_short_trajectory_bitexact=True if result.wasSuccessful() else None,
        wrong_error_gaming_possible_and_recorded=True)
    (root/'MODEL_TESTS.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
