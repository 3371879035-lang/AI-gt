import copy,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
import label_clamped_pc as m
import test_member_objective as fixtures
ROOT=Path(__file__).resolve().parent
NAMES=['x'+str(i) for i in range(21)]+['spout_no']
(ROOT/'.test_temp').mkdir(exist_ok=True);tempfile.tempdir=str(ROOT/'.test_temp')

class ClampedPCContracts(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(17)
 def data(self):
  rng=np.random.default_rng(6);x=rng.normal(size=(30,22));x[:,-1]=rng.integers(1,3,30)
  y=np.c_[500+30*x[:,0],125+5*x[:,1]];p=y+np.c_[3*x[:,2],x[:,3]]
  return x,y,p
 def config(self,**kwargs):return {**m.DEFAULTS,'width':8,'max_epochs':2,**kwargs}
 def test_label_clamp_changes_only_latent_and_has_finite_encoder_decoder_gradients(self):
  net=m.EnergyNet(21*5+4,self.config(),2);x=torch.randn(6,109);y=torch.randn(6,2,requires_grad=True)
  original=y.detach().clone();loss,t=net.training_loss(x,y,torch.ones(2),torch.tensor([1,2,3,4,5,0]));loss.backward()
  torch.testing.assert_close(y.detach(),original);self.assertTrue(torch.isfinite(loss))
  for v in (net.maps[0].weight.grad,net.blocks[0].qkv.weight.grad,net.decoder[-1].weight.grad):
   self.assertTrue(torch.isfinite(v).all());self.assertGreater(float(v.abs().sum()),0)
  self.assertIn('clamped_energy',t);self.assertIn('wrong_pair_energy',t)
 def test_control_omits_label_clamped_energy(self):
  net=m.EnergyNet(25,self.config(backbone='mlp',label_clamped=False),2)
  loss,t=net.training_loss(torch.randn(6,25),torch.randn(6,2),torch.ones(2),torch.tensor([1,2,3,4,5,0]))
  loss.backward();self.assertNotIn('clamped_energy',t);self.assertTrue(torch.isfinite(loss))
 def test_fixed_refit_query_population_cannot_change_parameters_or_fit_stats(self):
  x,y,p=self.data();c=self.config(backbone='mlp')
  a=m.fit_predict(c,x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,17,selected_settings={'epochs':2})
  b=m.fit_predict(c,x[:22],y[:22],p[:22],x[22:]*500,p[22:]+500,NAMES,17,selected_settings={'epochs':2})
  for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
  np.testing.assert_array_equal(a['model'].builder.prep.center,b['model'].builder.prep.center)
  with self.assertRaisesRegex(ValueError,'never both'):
   m.fit_predict(c,x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,17,selection_y=y[22:],selected_settings={'epochs':2})
 def test_zero_epoch_time_residual_preserves_both_parent_columns_exactly(self):
  x,y,p=self.data();a=m.fit_predict(self.config(backbone='mlp',target_mode='time_residual'),x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,17,selected_settings={'epochs':0})
  np.testing.assert_array_equal(a['prediction'],p[22:]);self.assertEqual(a['selected_settings']['epochs'],0)
 def test_saved_cold_prediction_and_steps_are_exact_and_parent_scope_is_correct(self):
  x,y,p=self.data()
  for mode in ('direct','time_residual'):
   a=m.fit_predict(self.config(backbone='mlp',target_mode=mode),x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,17,selected_settings={'epochs':2});model=a['model']
   with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
    path=Path(d)/'m.pt';model.save(path);loaded=m.ClampedModel.load(path);np.testing.assert_array_equal(loaded.predict(x[22:],p[22:]),a['prediction'])
   pp,e=model.predict_with_steps(x[22:],p[22:],steps=3,diagnostics=True);np.testing.assert_array_equal(pp,a['prediction']);self.assertEqual(len(e),4)
   if mode=='direct':np.testing.assert_array_equal(model.predict(x[22:],p[22:]+50),a['prediction'])
   else:
    np.testing.assert_array_equal(pp[:,0],p[22:,0]);np.testing.assert_allclose(model.predict(x[22:],p[22:]+7)-pp,7,rtol=0,atol=1e-10)
 def test_warm_latents_are_fit_bound_frozen_and_self_contained_on_reload(self):
  f=fixtures.JointTests();f.setUp()
  try:
   f.y[:,1]=[4.,5.,6.,7.];c={**f.config,**self.config(backbone='warm_latents',target_mode='time_residual')}
   a=m.fit_predict(c,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings={'epochs':2});model=a['model']
   self.assertEqual(model.builder.output_dim,35);self.assertEqual(a['selected_settings']['warm_expert_count'],7)
   self.assertTrue(all(not p.requires_grad for p in model.builder.network.parameters()))
   path=f.root/'new.pt';model.save(path)
   for e in f.entries:Path(e['checkpoint_path']).unlink()
   Path(f.entries[0]['source_path']).unlink()
   loaded=m.ClampedModel.load(path);np.testing.assert_array_equal(loaded.predict(f.qx,f.qparent),a['prediction'])
   self.assertNotIn('warm_entries',model.config);self.assertNotIn('fit_idx',a['selected_settings'])
  finally:f.tearDown()
 def test_warm_query_overlap_and_deployment_weights_are_rejected(self):
  f=fixtures.JointTests();f.setUp()
  try:
   c={**f.config,**self.config(backbone='warm_latents',target_mode='time_residual')}
   call=lambda c:m.fit_predict(c,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings={'epochs':0})
   with self.assertRaisesRegex(ValueError,'overlaps'):call({**c,'query_idx':[10,20]})
   path=Path(f.entries[0]['metadata_path']);v=json.loads(path.read_text('utf-8'));v['fitted_full_data_model_loaded']=True;path.write_text(json.dumps(v),'utf-8');f.entries[0]['metadata_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
   with self.assertRaisesRegex(ValueError,'contaminated'):call(c)
  finally:f.tearDown()
 def test_epoch_is_chosen_only_by_internal_selection_curve(self):
  x,y,p=self.data();a=m.fit_predict(self.config(backbone='mlp',target_mode='time_residual'),x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,17,selection_y=y[22:])
  self.assertEqual(a['selected_settings']['epochs'],min(a['curves'],key=lambda q:q['selection_wmape'])['epoch'])

 def test_actual_additive_quantile_warm_hidden_shapes(self):
  f=fixtures.JointTests();f.setUp()
  try:
   raw=(ROOT/'data/warm_experts/source/distribution.py').read_bytes();source=f.root/'actual.py';source.write_bytes(raw)
   ns={'__name__':'_actual_clamped_test'};exec(compile(raw.decode('utf-8-sig'),str(source),'exec'),ns)
   for i,e in enumerate(f.entries):
    recipe=ns['validate_recipe'](dict(backbone='additive',mode='auxiliary_quantiles' if i==6 else 'median_mae',target_scope='time',input_features=['a','b'],width=4,depth=2))
    net=ns['_model'](2,f.y,[1],recipe,i);path=Path(e['checkpoint_path'])
    torch.save(dict(recipe=recipe,cols=[1],seed=i,center=[0.,0.],scale=[1.,1.],state_dict=net.state_dict()),path)
    e['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();e['source_path']=str(source);e['source_sha256']=hashlib.sha256(raw).hexdigest()
   c={**f.config,**self.config(backbone='warm_latents',target_mode='time_residual')}
   a=m.fit_predict(c,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings={'epochs':0})
   self.assertEqual(a['model'].builder.output_dim,63);np.testing.assert_array_equal(a['prediction'],f.qparent)
   self.assertTrue(np.isfinite(a['model'].builder.transform(f.qx)).all())
  finally:f.tearDown()

if __name__=='__main__':unittest.main()
