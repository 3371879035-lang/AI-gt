import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from model_common import Preprocessor,threads
from test_distribution_forest import NAMES
from conditional_median_experts import DEFAULTS,MixtureNet,MedianExpertModel,laplace_cdf,mixture_median,fit_predict

def data():
    r=np.random.default_rng(39);x=r.normal(size=(40,22));x[:,-1]=np.arange(40)%3
    y=np.c_[510+7*x[:,0],125+7*x[:,4]+3*x[:,9]**2]
    p=np.c_[np.full(40,512.),np.full(40,124.)]
    return x,y,p

def run(c=None,labels=None,query=None,epochs=3):
    x,y,p=data();c={**DEFAULTS,'width':12,'depth':2,'max_epochs':3,'patience':9,**(c or {})}
    q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,17,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_mixture_median_CDF_and_not_weighted_mean(self):
        threads();loc=torch.tensor([[0.,10.]],dtype=torch.float64)
        s=torch.ones_like(loc);p=torch.tensor([[.9,.1]],dtype=torch.float64)
        q=mixture_median(loc,s,p)
        self.assertAlmostEqual(float((p*laplace_cdf(q[:,None],loc,s)).sum()),.5,places=12)
        self.assertGreater(float((q-(p*loc).sum(1)).abs()),.8)
        same=mixture_median(torch.ones_like(loc)*3,s,p)
        self.assertAlmostEqual(float(same),3,places=12)

    def test_implicit_median_gradient_matches_finite_difference(self):
        threads();torch.manual_seed(3)
        loc=torch.randn(3,4,dtype=torch.float64,requires_grad=True)
        scale=(torch.rand(3,4,dtype=torch.float64)+.6).requires_grad_(True)
        logits=torch.randn(3,4,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda l,s,g:mixture_median(l,s,g.softmax(1)),(loc,scale,logits),eps=1e-5,atol=1e-5,rtol=1e-4))

    def test_real_responsibilities_and_independent_expert_gate_learning(self):
        threads();c={**DEFAULTS,'width':12,'depth':2,'expert_centers':[-1.2,-.4,.4,1.2]}
        torch.manual_seed(17);net=MixtureNet(49,9,c)
        x=torch.randn(20,49);truth=125*torch.exp(.06*torch.randn(20))
        opt=torch.optim.AdamW(net.parameters(),lr=.01)
        first=None
        for _ in range(3):
            opt.zero_grad();loss,st=net.fit_loss(x,truth,np.log(125),.06,8.)
            loss.backward();opt.step()
            if first is None:first=st
        self.assertAlmostEqual(sum(st['average_fit_responsibility']),1,places=6)
        self.assertGreater(float(net.gate_mlp[-1].weight.grad.abs().sum()),1e-7)
        for e in net.experts:
            self.assertGreater(float(e.body[0].weight.grad.abs().sum()),1e-7)
        self.assertNotEqual(first['average_fit_responsibility'],st['average_fit_responsibility'])

    def test_identical_initialization_controls_and_Attention_gradient(self):
        threads();c={**DEFAULTS,'width':12,'depth':2,'expert_centers':[-1.2,-.4,.4,1.2]}
        torch.manual_seed(4);a=MixtureNet(49,9,c)
        torch.manual_seed(4);b=MixtureNet(49,9,{**c,'gate':'uniform','shared_body':True})
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
        x=torch.randn(15,49);_,_,p=b.components(x);torch.testing.assert_close(p,torch.full_like(p,.25),rtol=0,atol=0)
        net=MixtureNet(49,9,{**c,'gate':'attention'});truth=125*torch.exp(.07*torch.randn(15))
        loss,_=net.fit_loss(x,truth,np.log(125),.07,9.);loss.backward()
        for w in (net.block.qkv.weight,net.gate_attention.weight):
            self.assertTrue(bool(torch.isfinite(w.grad).all()));self.assertGreater(float(w.grad.abs().sum()),1e-7)

    def test_query_parent_scope_and_positive_self_contained_reload(self):
        x,y,p=data();r=run();m=r['model'];q=x[:7].copy();alter=q.copy();alter[3:]=1e8
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],m.predict(alter,p[:7])[:3])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:7,0])
        other=p[:7].copy();other[:,1]+=900
        np.testing.assert_array_equal(m.predict(q,other)[:,1],r['prediction'][:,1])
        self.assertTrue(bool((r['prediction']>0).all()))
        self.assertLess(m.diagnostics(q)['max_CDF_median_residual'],1e-6)
        r2=run(query=alter)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,r2['model'].net.state_dict()[k],rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'m.pt';m.save(path);loaded=MedianExpertModel.load(path)
            np.testing.assert_array_equal(loaded.predict(q,p[:7]),r['prediction'])

    def test_inner_labels_only_epoch_and_outer_rebuilds_centers(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+50)
        self.assertEqual([v['training_objective'] for v in a['curves']],[v['training_objective'] for v in b['curves']])
        shifted=y.copy();shifted[:,1]=y[:,1]**1.3
        r=fit_predict({},x,shifted,p,x[:7],p[:7],NAMES,17,selected_settings={'epochs':2})
        center=np.median(np.log(shifted[:,1]));scale=np.std(np.log(shifted[:,1]))
        self.assertAlmostEqual(r['model'].center,center)
        np.testing.assert_allclose(r['model'].config['expert_centers'],np.quantile((np.log(shifted[:,1])-center)/scale,[.125,.375,.625,.875]))

    def test_failclosed_budget_labels_and_cancel(self):
        x,y,p=data()
        for c in ({'gate':'unknown'},{'experts':8},{'external_teacher':True}):
            with self.assertRaises(ValueError):run(c)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,17,selected_settings={'epochs':2},callback=stop)
        with self.assertRaises(ValueError):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,17,selection_y=y[:7],selected_settings={'epochs':2})

if __name__=='__main__':unittest.main()
