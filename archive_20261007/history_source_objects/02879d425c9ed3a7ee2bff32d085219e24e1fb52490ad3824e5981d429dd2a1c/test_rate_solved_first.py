"""Synthetic causal contracts only; never loads competition data or weights."""
from pathlib import Path
import hashlib
import json
import tempfile
import time
import types
import unittest
import numpy as np
import torch
import rate_solved_first as child

HERE=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
 'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff',
 'air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality',
 'consumption','fuel_rate','coke_rate','spout_no']
SOURCE='''import numpy as np
import torch
from torch import nn
def validate_recipe(p):return p
def _model(width,y,cols,p,seed):
    torch.manual_seed(seed)
    class Network(nn.Module):
        def __init__(self):
            super().__init__();self.backbone=nn.Sequential(nn.Linear(width,8),nn.Tanh());self.median_head=nn.Linear(8,1);self.register_buffer('log_center',torch.tensor([4.8]))
        def forward(self,x):return (self.log_center+self.median_head(self.backbone(x))).exp()
    return Network()
'''

def fixture(folder):
    rng=np.random.default_rng(814);x=rng.normal(size=(40,22));x[:,-1]=rng.integers(1,3,len(x))
    query=rng.normal(size=(7,22));query[:,-1]=1
    time_y=125*np.exp(.08*x[:,0]);iron_y=time_y*4.2*np.exp(.1*x[:,1])
    y=np.c_[iron_y,time_y];parent=np.c_[np.full(len(x),530.),np.full(len(x),120.)]
    qp=np.c_[np.full(len(query),530.),np.full(len(query),120.)]
    td=Path(folder);src=td/'fixture_source.py';src.write_text(SOURCE,'utf-8')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    module=types.ModuleType('_test_fixture');exec(SOURCE,module.__dict__);entries=[]
    for i in range(3):
        recipe=dict(input_features=NAMES[:5],mode='median_mae');net=module._model(5,np.ones((2,2)),[1],recipe,30+i)
        cp=dict(recipe=recipe,cols=[1],seed=30+i,state_dict=net.state_dict(),
                center=x[:,:5].mean(0).tolist(),scale=x[:,:5].std(0).tolist())
        weights=td/('weights'+str(i)+'.pt');torch.save(cp,weights)
        metadata=td/('metadata'+str(i)+'.json')
        metadata.write_text(json.dumps(dict(fit_idx=list(range(len(x))),evaluation_labels_used=False,
            source_sha256=sha(src),weights_sha256=sha(weights))),'utf-8')
        entries.append(dict(member_id=str(i),checkpoint_path=str(weights),checkpoint_sha256=sha(weights),
            metadata_path=str(metadata),metadata_sha256=sha(metadata),source_path=str(src),source_sha256=sha(src),coefficient=1.))
    config={**child.DEFAULTS,'required_expert_count':3,'max_epochs':2,'rate_max_epochs':2,
            'warm_entries':entries,'fit_idx':list(range(len(x))),
            'query_idx':list(range(len(x),len(x)+len(query)))}
    return config,x,y,parent,query,qp


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.temp=tempfile.TemporaryDirectory(dir=HERE)
        self.config,self.x,self.y,self.parent,self.query,self.qp=fixture(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def fixed(self,arm='solved_rate_joint',query=None,qp=None):
        c={**self.config,'arm':arm};settings={k:c[k] for k in child.DEFAULTS}
        settings.update(epochs=2,rate_epochs=2,rate_ready=True)
        return child.fit_predict(c,self.x,self.y,self.parent,
            self.query if query is None else query,self.qp if qp is None else qp,NAMES,991,selected_settings=settings)
    def test_clamped_Time_supervises_rate_without_Time_gradient(self):
        time_pred=torch.tensor([120.,125.],requires_grad=True)
        rate=torch.tensor([4.2,4.2],requires_grad=True)
        loss=child.clamped_rate_loss(rate,time_pred,torch.tensor([550.,580.]),565.)
        loss.backward();self.assertIsNone(time_pred.grad);self.assertGreater(float(rate.grad.abs().sum()),0.)
    def test_freeze_rate_raw_independence_and_matching_arms(self):
        joint=self.fixed();control=self.fixed('solved_rate_time_only')
        a,b=joint['model'],control['model']
        for x,y in zip(a.rate.parameters(),b.rate.parameters()):
            self.assertFalse(x.requires_grad);self.assertTrue(torch.equal(x,y))
        before=a.rate_prediction(self.query)
        with torch.no_grad():
            for p in a.body.net.parameters():p.add_(.01)
        np.testing.assert_array_equal(before,a.rate_prediction(self.query))
        self.assertGreater(abs(joint['prediction'][:,1]-control['prediction'][:,1]).mean(),1e-8)
        np.testing.assert_array_equal(joint['prediction'][:,0],self.qp[:,0])
    def test_guard_uses_real_AdamW_displacement_and_restores_rejected_moments(self):
        p=torch.nn.Parameter(torch.tensor([1.,-2.]));opt=torch.optim.AdamW([p],lr=.01,weight_decay=.2)
        # Establish nonzero optimizer moments before the comparison.
        child.optimizer_step(opt,[p],[torch.tensor([.1,.2])])
        primary=[torch.tensor([1.,-1.])];opposing=[torch.tensor([-5.,5.])]
        report=child.protected_adamw_step(opt,[p],primary,opposing)
        self.assertLessEqual(report['committed_direction'],0.)
        self.assertLessEqual(report['committed_direction'],report['primary_proposal_direction'])
        self.assertEqual(report['choice'],'primary')
        self.assertEqual(int(opt.state[p]['step']),2)
    def test_reload_and_query_population_do_not_fit(self):
        a=self.fixed();changed_query=self.query.copy();changed_query[1:]*=100
        b=self.fixed(query=changed_query)
        np.testing.assert_array_equal(a['prediction'][0],b['prediction'][0])
        for x,y in zip(a['model'].rate.parameters(),b['model'].rate.parameters()):self.assertTrue(torch.equal(x,y))
        path=Path(self.temp.name)/'model.pt';a['model'].save(path)
        restored=child.RateSolvedModel.load(path)
        np.testing.assert_array_equal(a['prediction'],restored.predict(self.query,self.qp))
        qp=self.qp.copy();qp[:,1]=1e6
        np.testing.assert_array_equal(a['prediction'],restored.predict(self.query,qp))
    def test_internal_rate_and_Time_epoch0_selection_and_refit(self):
        c={**self.config,'arm':'solved_rate_guarded_joint'}
        inner=np.c_[520*np.exp(.1*self.query[:,1]),125*np.exp(.08*self.query[:,0])]
        a=child.fit_predict(c,self.x,self.y,self.parent,self.query,self.qp,NAMES,991,selection_y=inner)
        settings=a['selected_settings'];self.assertIn(settings['rate_epochs'],[0,1,2]);self.assertIn(settings['epochs'],[0,1,2])
        b=child.fit_predict(c,self.x,self.y,self.parent,self.query,self.qp,NAMES,991,selected_settings=settings)
        self.assertEqual(b['selected_settings']['rate_epochs'],settings['rate_epochs'])
        self.assertEqual(b['selected_settings']['epochs'],settings['epochs'])
        with self.assertRaises(ValueError):
            child.fit_predict(c,self.x,self.y,self.parent,self.query,self.qp,NAMES,991,
                              selection_y=inner,selected_settings=settings)


if __name__=='__main__':
    tick=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(run=result.testsRun,passed=result.testsRun-len(result.errors)-len(result.failures),
        failures=len(result.failures),errors=len(result.errors),seconds=time.monotonic()-tick,
        synthetic_only=True,competition_training_started=False)
    (HERE/'ENGINEERING_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    raise SystemExit(not result.wasSuccessful())
