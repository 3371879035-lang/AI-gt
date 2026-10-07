"""Crossfit membership, causal routing/control, scope, and reproduction contracts."""
import copy,json,hashlib,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from sklearn.model_selection import KFold
import crossfit_disagreement_routing as m
import test_member_objective as fixture
from projection_ridge_response import TIME_FIELDS
NAMES=['a','b']+[n for n in TIME_FIELDS if n!='spout_no']+['o'+str(i) for i in range(10)]+['spout_no']

def toy_oof(x,y,names,cp,sources,idx,seed,callback=None):
    if callback:callback()
    rng=np.random.default_rng(13);v=np.repeat(y[:,1:2],len(cp),axis=1)+rng.normal(0,2,(len(x),len(cp)))
    return v,[dict(fake_for_scope_engineering_only=True,fit_rows=len(x),not_predictive_evidence=True)]

class Contracts(unittest.TestCase):
    def setUp(self):
        self.f=fixture.JointTests();self.f.setUp();rng=np.random.default_rng(9)
        self.x=rng.normal(size=(60,22));self.x[:,-1]=np.arange(60)%3;self.q=self.x[:9]+.1
        self.y=np.c_[500+3*self.x[:,0],125+5*self.x[:,2]];self.p=self.y+np.array([1.,2.]);self.qp=self.p[:9]
        self.cfg={'warm_entries':self.f.entries,'fit_idx':list(range(100,160)),'query_idx':list(range(200,209)),'max_epochs':3}
        for e in self.f.entries:
            path=Path(e['metadata_path']);path.write_text(json.dumps({'fit_idx':self.cfg['fit_idx'],'fit_labels_only':True}),'utf8');e['metadata_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    def tearDown(self):self.f.tearDown()
    def run_model(self,labels=None,settings=None,q=None,qp=None,y=None,cfg=None):
        with patch.object(m,'crossfit_members',side_effect=toy_oof):
            return m.fit_predict(cfg or self.cfg,self.x,self.y if y is None else y,self.p,self.q if q is None else q,self.qp if qp is None else qp,NAMES,17,
                selection_y=labels,selected_settings=settings if labels is None else None)
    def test_crossfit_heldout_labels_excluded_and_coverage(self):
        calls=[]
        def train(c,x,y,q,seed,feature_names):
            calls.append((x[:,0].copy(),q[:,0].copy()));pred=np.tile(y.mean(0),(len(q),1));return pred,{'selected_epochs':2,'inner':{'selected_epochs':2}}
        x=self.x.copy();x[:,0]=np.arange(60);cp=[{'recipe':{},'seed':3}];source=['pass']
        a,t=m.crossfit_members(x,self.y,NAMES,cp,source,np.arange(60),17,trainer=train)
        tr,va=list(KFold(3,shuffle=True,random_state=17).split(x))[0];yy=self.y.copy();yy[va,1]+=90
        b,_=m.crossfit_members(x,yy,NAMES,cp,source,np.arange(60),17,trainer=train)
        np.testing.assert_array_equal(a[va],b[va]);self.assertEqual(len(t),3)
        self.assertTrue(all(not set(a)&set(b) for a,b in calls))
        self.assertEqual(sum(z['heldout_rows'] for z in t),60)
    def test_exact_disagreement_zero_init_gradient_and_unbounded_signed_gate(self):
        torch.manual_seed(4);g=m.DisagreementGate(5,7,16);z=torch.randn(60,5);d=torch.randn(60,7,dtype=torch.double)
        torch.testing.assert_close(g(z,d),torch.zeros(60,dtype=torch.double),rtol=0,atol=0)
        parent=torch.full((60,),125.,dtype=torch.double);truth=parent+2*d[:,0]
        loss=m.routing_objective(g,z,d,parent,truth,5.,False);loss.backward()
        self.assertGreater(float(g.context[-1].weight.grad.abs().sum()),0)
        manual=(parent+5*g(z,d)-truth).abs().mean()/5
        torch.testing.assert_close(loss,manual,rtol=0,atol=0)
        with torch.no_grad():g.context[-1].bias.fill_(-4);g.global_weights.fill_(5)
        self.assertLess(float(g.context(z).mean()),-3);self.assertGreater(float(g.global_weights.mean()),4)
    def test_actual_gate_learning_control_and_teacher_freeze(self):
        a=self.run_model(settings={'epochs':3,'global_control_epochs':2});mod=a['model']
        self.assertTrue(any(p.abs().sum()>0 for p in mod.gate.context[-1].parameters()))
        self.assertGreater(float(mod.gate.global_weights.abs().sum()),0)
        self.assertTrue(all(not p.requires_grad for p in mod.experts.net.parameters()))
        np.testing.assert_array_equal(a['prediction'][:,0],self.qp[:,0]);np.testing.assert_array_equal(mod.predict_control(self.q,self.qp)[:,0],self.qp[:,0])
        self.assertEqual(mod.context_epoch,3);self.assertEqual(mod.global_epoch,2)
        self.assertFalse(np.array_equal(mod.predict(self.q,self.qp),mod.predict_control(self.q,self.qp)))
    def test_query_population_truth_and_other_target_scope(self):
        a=self.run_model(settings={'epochs':3,'global_control_epochs':2});q=np.r_[self.q,self.q*2];qp=np.r_[self.qp,self.qp];cfg={**self.cfg,'query_idx':list(range(200,218))}
        b=self.run_model(settings={'epochs':3,'global_control_epochs':2},q=q,qp=qp,cfg=cfg)
        for k,v in a['model'].gate.state_dict().items():torch.testing.assert_close(v,b['model'].gate.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_allclose(a['prediction'],b['prediction'][:9],atol=1e-5,rtol=2e-7)
        c=self.run_model(labels=self.y[:9]);d=self.run_model(labels=self.y[:9]+np.array([0,40.]))
        for ra,rb in zip(c['curves'],d['curves']):
            for k in ['OOF_feature_fit_MAE_0','OOF_feature_fit_MAE_1','context_weight_variation']:
                if k in ra:self.assertEqual(ra[k],rb[k])
        yy=self.y.copy();yy[:,0]+=800;other=self.run_model(settings={'epochs':3,'global_control_epochs':2},y=yy)
        np.testing.assert_array_equal(other['prediction'],a['prediction'])
    def test_identity_inner_epochs_and_refit_preprocessing(self):
        a=self.run_model(labels=self.qp);self.assertEqual(a['selected_settings']['epochs'],0);self.assertEqual(a['selected_settings']['global_control_epochs'],0)
        np.testing.assert_array_equal(a['prediction'],self.qp);np.testing.assert_array_equal(a['model'].predict_control(self.q,self.qp),self.qp)
        b=self.run_model(labels=self.y[:9]);e=b['selected_settings']['epochs'];self.assertEqual(e,min(b['curves'],key=lambda r:r.get('selection_target_MAE_0',r['inner_parent_identity_MAE'] if r['epoch']==0 else float('inf')))['epoch'])
        orig=self.x.copy();self.x[:,0]+=10;new=self.run_model(settings={'epochs':1,'global_control_epochs':1});self.x=orig
        self.assertNotEqual(new['model'].prep.center[0],b['model'].prep.center[0])
    def test_save_load_control_and_complete_self_contained_experts(self):
        a=self.run_model(settings={'epochs':2,'global_control_epochs':2});model=a['model'];path=self.f.root/'m.pt';model.save(path)
        for e in self.f.entries:Path(e['checkpoint_path']).unlink()
        Path(self.f.entries[0]['source_path']).unlink();loaded=m.RoutingModel.load(path)
        np.testing.assert_array_equal(loaded.predict(self.q,self.qp),a['prediction'])
        np.testing.assert_array_equal(loaded.predict_control(self.q,self.qp),model.predict_control(self.q,self.qp))
    def test_reject_wrong_teacher_scope_configuration_and_cancel(self):
        for cfg in [{**self.cfg,'query_idx':[100]+list(range(201,209))},{**self.cfg,'fit_idx':list(reversed(self.cfg['fit_idx']))},{**self.cfg,'crossfit_folds':2}]:
            with self.assertRaises(ValueError):self.run_model(settings={'epochs':1,'global_control_epochs':1},cfg=cfg)
        def stop():raise RuntimeError('owned cancel')
        with self.assertRaisesRegex(RuntimeError,'owned cancel'):
            m.crossfit_members(self.x,self.y,NAMES,[{'recipe':{},'seed':3}],['pass'],self.cfg['fit_idx'],17,callback=stop)

if __name__=='__main__':unittest.main()
