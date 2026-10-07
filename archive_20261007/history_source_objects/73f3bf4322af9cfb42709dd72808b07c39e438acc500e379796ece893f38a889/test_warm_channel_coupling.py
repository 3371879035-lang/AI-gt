import sys,json,importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from warm_channel_coupling import WarmChannelCoupling,fit_predict
from worker import stage_config,save,sha
ROOT=Path(__file__).resolve().parents[1]

class WarmExtensionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp=tempfile.TemporaryDirectory(dir=ROOT);self.d=Path(self.temp.name)
        self.source=ROOT/'parent_engine/w07/source/distribution.py'
        spec=importlib.util.spec_from_file_location('_warm_test_source',self.source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        recipe=json.loads((ROOT/'parent_engine/w07/W07_RECIPE.json').read_text('utf-8'))['jobs']['pool_base_260975']['recipe']
        self.names=recipe['input_features'];rng=np.random.default_rng(8);self.x=rng.normal(size=(35,len(self.names)))
        self.y=np.tile([500.,120.],(35,1));self.y[:,1]+=self.x[:,0]*3
        base=m._model(len(self.names),self.y,[1],m.validate_recipe(recipe),260975)
        self.path=self.d/'weights.pt'
        torch.save(dict(recipe=recipe,seed=260975,cols=[1],center=np.zeros(len(self.names)).tolist(),scale=np.ones(len(self.names)).tolist(),state_dict=base.state_dict()),self.path)
        self.c=dict(family='warm_channel_coupling',coupling='attention',readout='joint_pc',member_coefficient=.5*.3/7+.5/16,
            warm_checkpoint_path=str(self.path),warm_checkpoint_sha256=sha(self.path),warm_source_path=str(self.source),warm_source_sha256=sha(self.source))
        self.parent=np.tile([500.,120.],(35,1))
    def tearDown(self):self.temp.cleanup()
    def test_zero_origin_and_gradient_restore(self):
        model=WarmChannelCoupling(self.c,self.names,4);state,_=model.initialize(self.x,self.y);model.epochs=1
        np.testing.assert_array_equal(model.predict(self.x,self.parent),self.parent)
        inference,_=model.infer(state,training=True);(inference.sum()).backward()
        self.assertGreater(float(model.coupling.head.bias.grad.abs().sum()),0)
        before={k:v.detach().clone() for k,v in model.original.state_dict().items()}
        trained=fit_predict(self.c,self.x,self.y,self.parent,self.x[:4],self.parent[:4],self.names,4,
            selected_settings=dict(epochs=3,coupling='attention',readout='joint_pc'))
        for k,v in trained['model'].original.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        p=self.d/'model.pt';trained['model'].save(p)
        np.testing.assert_array_equal(trained['prediction'],WarmChannelCoupling.load(p).predict(self.x[:4],self.parent[:4]))
        self.assertGreater(float(np.abs(trained['prediction'][:,1]-120).max()),0)
    def test_refit_does_not_see_query(self):
        f=dict(epochs=3,coupling='bilinear',readout='direct');c={**self.c,**{k:f[k] for k in ('coupling','readout')}}
        a=fit_predict(c,self.x,self.y,self.parent,self.x[:4],self.parent[:4],self.names,4,selected_settings=f)
        b=fit_predict(c,self.x,self.y,self.parent,self.x[:4]*99,self.parent[:4],self.names,4,selected_settings=f)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])
        with self.assertRaises(ValueError):fit_predict(c,self.x,self.y,self.parent,self.x[:4],self.parent[:4],self.names,4,selected_settings=f,selection_y=self.y[:4])
    def test_warm_query_scope_rejected(self):
        meta=self.d/'MODEL.json';save(meta,dict(fit_idx=[0,1],evaluation_labels_used=False,source_sha256=sha(self.source)))
        manifest=self.d/'manifest.json';save(manifest,dict(selection=dict(checkpoint_path=str(self.path),checkpoint_sha256=sha(self.path),metadata_path=str(meta),metadata_sha256=sha(meta))))
        fold=dict(warm_manifest_path=str(manifest),warm_manifest_sha256=sha(manifest))
        job=dict(config=self.c,root=str(ROOT),source_dir=str(ROOT),source_files={'parent_engine/w07/source/distribution.py':sha(self.source)})
        stage_config(job,fold,'selection',np.array([0,1]),np.array([2]))
        with self.assertRaises(ValueError):stage_config(job,fold,'selection',np.array([0,1]),np.array([1]))
        with self.assertRaises(ValueError):stage_config(job,fold,'selection',np.array([1,0]),np.array([2]))

    def test_bridge_adds_missing_inputs_and_preserves_parent_at_origin(self):
        extra=np.linspace(-3,3,len(self.x))[:,None]
        x=np.column_stack([self.x,extra]);names=self.names+['new_official_field']
        c={**self.c,'bridge_missing_fields':True,'coupling':'bilinear','readout':'direct'}
        m=WarmChannelCoupling(c,names,4);state,_=m.initialize(x,self.y);m.epochs=1
        self.assertEqual(m.extra_columns,[len(self.names)])
        self.assertEqual(state.shape[1],len(self.names)+3+1)
        np.testing.assert_array_equal(m.predict(x,self.parent),self.parent)
        changed=x.copy();changed[:,-1]+=3
        self.assertGreater(float((m.original_state(changed)[0]-state).abs().sum()),0)
        np.testing.assert_array_equal(m.extra_center,extra.mean(0))
    def test_bridge_refit_is_query_independent_and_portably_saved(self):
        x=np.column_stack([self.x,np.arange(len(self.x))]);names=self.names+['new_official_field']
        c={**self.c,'bridge_missing_fields':True,'training_objective':'composition_lad','coupling':'bilinear','readout':'direct'}
        fixed={'epochs':3,'coupling':'bilinear','readout':'direct'}
        a=fit_predict(c,x,self.y,self.parent,x[:4],self.parent[:4],names,4,selected_settings=fixed)
        b=fit_predict(c,x,self.y,self.parent,x[:4]*99,self.parent[:4],names,4,selected_settings=fixed)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])
        path=self.d/'bridge.pt';a['model'].save(path)
        np.testing.assert_array_equal(a['prediction'],WarmChannelCoupling.load(path).predict(x[:4],self.parent[:4]))

if __name__=='__main__':unittest.main()
