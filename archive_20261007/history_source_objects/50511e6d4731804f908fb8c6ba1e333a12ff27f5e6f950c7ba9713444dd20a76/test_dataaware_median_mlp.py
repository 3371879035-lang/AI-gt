"""Causal initialization and supervised-boundary tests on legal current-fit rows."""
import copy,json,pathlib,tempfile,unittest
import numpy as np,torch
import dataaware_median_mlp as m
ROOT=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');HERE=pathlib.Path(__file__).resolve().parent
class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.threads()
        with np.load(ROOT/'data/parents_w07/dev0/predictions.npz') as p:idx=p['selection_train_idx'][:72]
        with np.load(ROOT/'data/dataset.npz') as z:cls.x=z['X'][idx].copy();cls.y=z['y'][idx].copy();cls.names=z['names'].tolist()
    def fit(self,arm='dataaware',truth=None,fixed=None,q=None):
        return m.fit_predict(dict(initialization=arm,max_epochs=2),self.x[:48],self.y[:48],None,
           self.x[48:] if q is None else q,None,self.names,71,
           selection_y=(self.y[48:] if truth is None else truth) if fixed is None else None,selected_settings=fixed)
    def test_dataaware_unitvariance_and_causal_initialization_control(self):
        prep=m.FitPrep(self.x[:48],self.names);tx=torch.from_numpy(prep.transform(self.x[:48]))
        a=m.MedianNet(prep.output_dim,m.DEFAULTS,17);b=m.MedianNet(prep.output_dim,m.DEFAULTS,17)
        neutral=m.initialize(a,tx,'neutral',17);aware=m.initialize(b,tx,'dataaware',17)
        for k,v in a.state_dict().items():
            if not k.startswith(('blocks.','head.')):self.assertTrue(torch.equal(v,b.state_dict()[k]))
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        self.assertFalse(torch.equal(a.head.weight,b.head.weight))
        for q in aware:
            self.assertEqual(q['degenerate_units_below_floor'],0)
            self.assertAlmostEqual(q['preactivation_std_after_min'],1,places=5)
            self.assertAlmostEqual(q['preactivation_std_after_max'],1,places=5)
        # Initializer uses X only; modified fit X legitimately changes conditioned weights.
        changed=m.MedianNet(prep.output_dim,m.DEFAULTS,17)
        m.initialize(changed,tx*torch.linspace(.7,1.3,tx.shape[1]),'dataaware',17)
        self.assertFalse(torch.equal(changed.blocks[0].weight,b.blocks[0].weight))
    def test_trainable_activation_interpolates_and_has_real_gradient(self):
        net=m.MedianNet(24,m.DEFAULTS,19);z=torch.linspace(-3,3,256)[None]
        torch.testing.assert_close(net.mix(z,0),torch.nn.functional.mish(z))
        with torch.no_grad():net.alpha[0].zero_()
        torch.testing.assert_close(net.mix(z,0),z)
        net.alpha[0].grad=None;net.mix(z,0).sum().backward();self.assertGreater(float(net.alpha[0].grad.norm()),.1)
    def test_optimizer_partition_and_fixed_schedule(self):
        net=m.MedianNet(24,m.DEFAULTS,7);g=m.parameter_groups(net)
        ids=[id(p) for q in g for p in q['params']];self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),set(id(p) for p in net.parameters()))
        self.assertEqual(m.schedules(1,0,5,m.DEFAULTS),(0.,1.))
        vals=[m.schedules(1+int(t*256),0,5,m.DEFAULTS)[0] for t in [0,.02,.066,.1,.2,.466,.8]]
        self.assertTrue(any(vals[i]>vals[i+1] for i in range(len(vals)-1)))
        lr,reg=m.schedules(200,0,5,m.DEFAULTS);self.assertLess(reg,1.)
    def test_exact_physical_WMAPE_gradient(self):
        z=torch.tensor([.2,-.4],requires_grad=True);truth=torch.tensor([105.,115.])
        loss=m.physical_loss(z,110.,20.,truth,110.)
        torch.testing.assert_close(loss,(110+20*z-truth).abs().mean()/110)
        loss.backward();self.assertTrue((z.grad.abs()>0).all())
    def test_inner_targets_only_select_not_train_and_targets_independent(self):
        a=self.fit();y=self.y[48:].copy();y[:,0]*=1.3;b=self.fit(truth=y)
        for ca,cb in zip(a['curves'],b['curves']):
            self.assertEqual({k:v for k,v in ca.items() if k!='inner_target_MAE'},{k:v for k,v in cb.items() if k!='inner_target_MAE'})
        self.assertEqual(a['selected_settings']['target_epochs'][1],b['selected_settings']['target_epochs'][1])
        for k,v in a['model'].nets[1].state_dict().items():self.assertTrue(torch.equal(v,b['model'].nets[1].state_dict()[k]))
    def test_refit_query_invariance_cold_roundtrip_and_epoch0(self):
        s=self.fit()['selected_settings'];a=self.fit(fixed=s);b=self.fit(fixed=s,q=self.x[48:]*20)
        self.assertEqual(a['curves'],b['curves'])
        for na,nb in zip(a['model'].nets,b['model'].nets):
            for k,v in na.state_dict().items():self.assertTrue(torch.equal(v,nb.state_dict()[k]))
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            p=pathlib.Path(temp)/'model.pt';a['model'].save(p);loaded=m.IndependentModel.load(p)
            np.testing.assert_array_equal(loaded.predict(self.x[48:]),a['prediction'])
        zero={**s,'target_epochs':[0,0],'epochs':0};r=self.fit(fixed=zero)
        self.assertEqual([q['epoch'] for q in r['curves']],[0,0]);self.assertTrue((r['prediction']>0).all())
    def test_failclosed_and_mechanisms_really_learn(self):
        r=self.fit();rows=[q for q in r['curves'] if q['epoch']>0]
        for q in rows:
            self.assertTrue(all(v>0 for v in q['gradient_norm_by_group'].values()))
        self.assertTrue(any(abs(q['alpha_mean']-1)>1e-6 for q in rows))
        with self.assertRaises(ValueError):m.fit_predict({'width':128},self.x,self.y,None,self.x[:2],None,self.names,1,selection_y=self.y[:2])
        with self.assertRaises(ValueError):self.fit(fixed={**r['selected_settings'],'schedule_horizon':2})

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    import hashlib
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
      source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'dataaware_median_mlp.py',pathlib.Path(__file__)]},
      actual_official_currentfit_rows=True,formal_training=False,worker_smoke=False)
    (HERE/'MECHANISM_TEST_REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
