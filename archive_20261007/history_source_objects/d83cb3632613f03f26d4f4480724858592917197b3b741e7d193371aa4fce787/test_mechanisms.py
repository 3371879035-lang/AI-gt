"""Actual causal, serialization and stage-boundary tests on synthetic fixtures.

No competition pilot training is launched by this file. Small synthetic
forward/backward contracts test the new mechanisms, never their score benefit.
"""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
import torch
import attention_equilibrium_pc as pc
import paired_local_affine as pair
from model_common import Preprocessor,threads

NAMES = ['total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp',
    'hot_air_temp','coal_rate','all_quality','air_press_ratio','coke_rate']+\
    ['fixture_field_'+str(i) for i in range(12)]+['spout_no']


def fixture():
    rng = np.random.default_rng(512)
    x = rng.normal(size=(64,22))
    x[:,-1] = np.repeat(np.arange(4),16)
    y = np.c_[np.exp(6.+.04*x[:,0]),np.exp(4.8+.09*x[:,1]-.07*x[:,3])]
    return x,y


class MechanismContracts(unittest.TestCase):
    def setUp(self):
        threads()
        self.x,self.y = fixture()

    def pc(self):
        c = {**pc.DEFAULTS,'width':16,'latent1':6,'latent2':4,'layers':1}
        prep = Preprocessor(self.x,NAMES,c['n_bins'])
        torch.manual_seed(64)
        net = pc.EquilibriumNet(prep.output_dim,c)
        tx = torch.from_numpy(prep.transform(self.x))
        return net,tx

    def test_exact_joint_stationarity_energy_and_clamp(self):
        net,tx = self.pc()
        p,t = net(tx)
        diag = net.diagnostics(tx)
        self.assertLess(diag['exact_stationarity_max'],2e-5)
        self.assertLess(diag['energy_increase_max'],1e-5)
        self.assertGreater(diag['minimum_eigenvalue'],0)
        truth = torch.randn(len(tx),2)
        clamped = net.solve_clamped(t['H'],t['b'],truth)
        self.assertTrue(torch.equal(clamped[:,-2:],truth))
        residual = (t['H']@clamped.unsqueeze(-1)).squeeze(-1)-t['b']
        self.assertLess(float(residual[:,:-2].abs().max().detach()),2e-5)

    def test_joint_response_is_active_and_cut_has_causal_effect(self):
        net,tx = self.pc()
        p,t = net(tx)
        initial = net.initial(t['a'])[:,-2:]
        self.assertGreater(float((p-initial).abs().mean().detach()),1e-4)
        self.assertGreater(net.diagnostics(tx)['coupling_cut_prediction_change'],1e-4)
        # Change measured values after freezing attention anchor/precision.
        h,b,_,_ = net.system(t['a'],t['precision']/net.c['measurement_weight'],t['v']+1.)
        altered = net.solve_free(h,b)[:,-2:]
        self.assertGreater(float((altered-p).abs().mean().detach()),1e-4)

    def test_implicit_gradient_reaches_attention_and_all_joint_operators(self):
        net,tx = self.pc()
        p,_ = net(tx)
        (p-torch.randn_like(p)).square().mean().backward()
        for parameter in [net.P,net.C,net.measurement,net.anchor.weight,
                          net.precision.weight,net.blocks[0].qkv.weight]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()),1e-9)

    def test_exact_solver_float64_gradcheck(self):
        torch.manual_seed(62)
        raw = torch.randn(2,6,6,dtype=torch.double)
        h = (raw.transpose(-1,-2)@raw+torch.eye(6,dtype=torch.double)).requires_grad_()
        b = torch.randn(2,6,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(pc.EquilibriumNet.solve_free,(h,b),fast_mode=True))

    def pair(self,pair_weight=.25):
        config = dict(prototypes=6,pair_weight=pair_weight,max_epochs=0)
        result = pair.fit_predict(config,self.x,self.y,None,self.x[:8],None,NAMES,51,
                                  selected_settings={'epochs':0})
        tx = torch.from_numpy(result['model'].prep.transform(self.x))
        return result,tx

    def test_pair_graph_is_fit_only_same_nominal_and_nonself(self):
        result,tx = self.pair()
        partners = result['model'].net.partners.numpy()
        self.assertTrue((partners!=np.arange(len(tx))[:,None]).all())
        self.assertTrue((self.x[partners,-1]==self.x[:,-1,None]).all())
        self.assertEqual(partners.shape,(len(self.x),2))
        self.assertFalse(result['model'].net.graph_diagnostics['query_graph_created'])

    def test_pair_difference_supervision_changes_actual_gradients(self):
        result,tx = self.pair()
        model = result['model']
        ty = torch.from_numpy(self.y.astype('float32'))
        ny = torch.from_numpy(((np.log(self.y)-model.center)/model.scale).astype('float32'))
        denom = ty.mean(0)
        ix = np.arange(12)
        # Perturb true current-fit regression, so no exact fixture regression
        # could make the nonzero pair supervision accidentally unobservable.
        with torch.no_grad():
            model.net.local_offsets.add_(torch.randn_like(model.net.local_offsets)*.1)
            model.net.local_slopes.add_(torch.randn_like(model.net.local_slopes)*.1)
        loss,_ = model.net.fit_loss(model,tx,ty,ny,denom,ix)
        loss.backward()
        g_pair = model.net.global_w.grad.clone()
        self.assertGreater(float(model.net.centers.grad.norm()),1e-9)
        model.net.zero_grad(set_to_none=True)
        model.net.c['pair_weight'] = 0.
        no_pair,_ = model.net.fit_loss(model,tx,ty,ny,denom,ix)
        no_pair.backward()
        self.assertGreater(float((g_pair-model.net.global_w.grad).norm()),1e-8)

    def test_selection_refit_contract_preprocessing_and_reload(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            for module in [pc,pair]:
                config = dict(max_epochs=0)
                if module is pc:
                    config.update(width=16,latent1=6,latent2=4,layers=1)
                result = module.fit_predict(config,self.x[:40],self.y[:40],None,
                    self.x[40:],None,NAMES,46,selected_settings={'epochs':0})
                model = result['model']
                path = Path(folder)/(module.__name__+'.pt')
                model.save(path)
                loaded = model.__class__.load(path)
                np.testing.assert_array_equal(loaded.predict(self.x[40:]),result['prediction'])
                # Parent is ignored for scratch models and cannot drive output.
                np.testing.assert_array_equal(loaded.predict(self.x[40:],np.ones((24,2))*1e8),result['prediction'])
                np.testing.assert_allclose(model.prep.center,np.median(self.x[:40],0))
                with self.assertRaises(ValueError):
                    module.fit_predict(config,self.x[:40],self.y[:40],None,self.x[40:],None,NAMES,46,
                        selection_y=self.y[40:],selected_settings={'epochs':0})

    def test_no_query_statistics_or_fit_edge_ids_after_refit(self):
        result,tx = self.pair()
        altered = self.x[:8].copy()
        altered[:,0] += 1e5
        before = copy.deepcopy(result['model'].prep.__dict__)
        _ = result['model'].predict(altered)
        np.testing.assert_array_equal(before['center'],result['model'].prep.center)
        np.testing.assert_array_equal(before['scale'],result['model'].prep.scale)
        self.assertEqual(result['model'].net.partners.shape,(64,2))


if __name__=='__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MechanismContracts)
    tick = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(passed=result.testsRun-len(result.failures)-len(result.errors),
        run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        seconds=time.monotonic()-tick,synthetic_fixture_only=True,competition_training_started=False)
    Path(__file__).with_name('TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    raise SystemExit(not result.wasSuccessful())
