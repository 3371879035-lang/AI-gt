"""Mechanism contracts; synthetic and real-teacher engineering, not CV evidence."""
import copy, hashlib, json, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from sklearn.model_selection import KFold
import aligned_crossfit_committee as a
from crossfit_disagreement_routing import DisagreementGate, routing_objective
from member_objective import _validate_scope

ROOT=Path(__file__).resolve().parent
TOY='''
import numpy as np, torch, hashlib
from torch import nn
def validate_recipe(p):return p
class N(nn.Module):
 def __init__(self):
  super().__init__();self.backbone=nn.Linear(22,1,bias=False);self.median_head=nn.Linear(1,1)
 def forward(self,x):return self.median_head(self.backbone(x))
def _model(d,y,cols,p,seed):return N()
def fit_predict(p,x,y,q,seed,feature_names):
 global EXPORTED_CHECKPOINT
 model=N()
 with torch.no_grad():
  model.backbone.weight.zero_();model.backbone.weight[0,0]=p['factor']
  model.median_head.weight.fill_(1);model.median_head.bias.fill_(float(y[:,1].mean()))
 EXPORTED_CHECKPOINT=dict(recipe=p,seed=seed,cols=[1],center=[0.]*22,scale=[1.]*22,state_dict=model.state_dict())
 with torch.no_grad():v=model(torch.tensor(q,dtype=torch.float32)).numpy().astype(float)
 out=np.tile(y.mean(0),(len(q),1));out[:,1]=v[:,0]
 return out,dict(training_data_sha256=hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),inner=dict(selected_epochs=1),selected_epochs=1,fitted_state_sha256='synthetic')
'''

class ToyBound:
    def __init__(self,c,x,q,names,seed):
        self.checkpoints=[dict(recipe=dict(factor=v,mode='median_mae',input_features=list(names)),seed=seed) for v in (.1,.4)]
        self.sources=[TOY,TOY]

class Contracts(unittest.TestCase):
    def setUp(self):
        a.threads();rng=np.random.default_rng(42)
        self.x=rng.normal(size=(60,22));self.x[:,21]=rng.integers(0,2,60)
        self.y=np.column_stack((500+self.x[:,0],120+2*self.x[:,0]))
        self.parent=np.column_stack((500+0*self.x[:,0],120+0*self.x[:,0]))
        self.names=np.load(ROOT/'data/dataset.npz',allow_pickle=False)['names'].tolist()
        self.config=dict(fit_idx=list(range(60)),query_idx=list(range(100,105)),warm_entries=[])
    def rebuild(self,y=None):
        b=ToyBound({},self.x,self.x[:5],self.names,7)
        return a.rebuild_committees(self.x,self.y if y is None else y,self.names,b.checkpoints,b.sources,list(range(60)),7)
    def fit(self,q=None,parent=None):
        with patch.object(a,'BoundExperts',ToyBound):
            return a.fit_predict(self.config,self.x,self.y,self.parent,self.x[:5] if q is None else q,
                self.parent[:5] if parent is None else parent,self.names,7,
                selected_settings=dict(epochs=3,global_control_epochs=2))
    def test_same_exported_functions_and_exact_once(self):
        oof,groups,trace=self.rebuild();coverage=np.zeros(60,int)
        for ids,t in groups:
            np.testing.assert_array_equal(t.values(self.x[ids]),oof[ids]);coverage[ids]+=1
        np.testing.assert_array_equal(coverage,np.ones(60));self.assertEqual(len(trace),6)
    def test_meta_label_mutation_cannot_change_own_teachers(self):
        o,groups,tr=self.rebuild();ids=groups[0][0];changed=self.y.copy();changed[ids,1]+=50
        o2,g2,tr2=self.rebuild(changed)
        np.testing.assert_array_equal(groups[0][1].values(self.x),g2[0][1].values(self.x))
        self.assertEqual(tr[0]['teacher_training_arrays_sha256'],tr2[0]['teacher_training_arrays_sha256'])
        self.assertFalse(np.array_equal(groups[1][1].values(self.x),g2[1][1].values(self.x)))
    def test_query_features_and_parent_do_not_change_fit(self):
        left=self.fit();right=self.fit(self.x[:5]*3,self.parent[:5]+10)
        for gl,gr in zip(left['model'].gates,right['model'].gates):
            for k,v in gl.state_dict().items():self.assertTrue(torch.equal(v,gr.state_dict()[k]))
        self.assertEqual(left['curves'],right['curves'])
    def test_identity_and_other_target_and_reload(self):
        r=self.fit();m=r['model'];self.assertTrue(np.array_equal(r['prediction'][:,0],self.parent[:5,0]))
        with tempfile.TemporaryDirectory(dir=ROOT) as p:
            f=Path(p)/'m.pt';m.save(f);loaded=a.AlignedCommittee.load(f)
            np.testing.assert_array_equal(m.predict(self.x[:5],self.parent[:5]),loaded.predict(self.x[:5],self.parent[:5]))
            np.testing.assert_array_equal(m.predict_control(self.x[:5],self.parent[:5]),loaded.predict_control(self.x[:5],self.parent[:5]))
        m.epochs=[0,0];np.testing.assert_array_equal(m.predict(self.x[:5],self.parent[:5]),self.parent[:5])
    def test_context_gradient_does_not_train_global_control(self):
        g=DisagreementGate(3,2,16);z=torch.ones(5,3);d=torch.tensor([[1.,-1.]]*5,dtype=torch.float64)
        routing_objective(g,z,d,torch.ones(5)*100,torch.ones(5)*101,2,False).backward()
        self.assertIsNone(g.global_weights.grad);self.assertGreater(g.context[-1].weight.grad.abs().sum(),0)
    def test_actual_scope_rejects_query_overlap(self):
        manifest=json.loads((ROOT/'data/warm_experts/dev0/manifest.json').read_text('utf-8'))['selection']
        c=dict(fit_idx=manifest['fit_idx'],query_idx=manifest['query_idx'])
        _validate_scope(c,manifest['entries'],len(c['fit_idx']),len(c['query_idx']))
        c['query_idx']=list(c['query_idx']);c['query_idx'][0]=c['fit_idx'][0]
        with self.assertRaises(ValueError):_validate_scope(c,manifest['entries'],len(c['fit_idx']),len(c['query_idx']))
    def test_real_teacher_export_matches_reconstructed_function(self):
        manifest=json.loads((ROOT/'data/warm_experts/dev0/manifest.json').read_text('utf-8'))['selection']
        e=manifest['entries'][0];cp=torch.load(e['checkpoint_path'],map_location='cpu',weights_only=True)
        source=Path(e['source_path']).read_text('utf-8-sig')
        module=types.ModuleType('own_actual_source');exec(compile(source,'<test-actual-teacher>','exec'),module.__dict__)
        recipe=copy.deepcopy(cp['recipe']);recipe.update(epochs=3,min_epochs=1,eval_every=1,patience=2)
        pred,meta=module.fit_predict(recipe,self.x,self.y,self.x[:5],seed=cp['seed'],feature_names=self.names)
        t=a.FrozenTeacherSet([module.EXPORTED_CHECKPOINT],[source],self.names,7)
        np.testing.assert_allclose(t.values(self.x[:5])[:,0],pred[:,1],rtol=2e-6,atol=2e-5)
        self.assertEqual(meta['selected_epochs'],meta['inner']['selected_epochs'])

if __name__=='__main__':unittest.main(verbosity=2)
