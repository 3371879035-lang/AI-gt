import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from difference_affine_faces import DEFAULTS,FaceNet,FaceModel,fit_predict
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads

def run(c=None,labels=None,query=None,epochs=4):
    x,y,p=data();c={**DEFAULTS,'max_epochs':4,'patience':9,**(c or {})}
    q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,42,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_exact_initial_cancellation_and_ridge_predictor(self):
        threads();x=np.array([[0.,0.],[1.,0.],[0.,1.]],dtype='float32')
        trend=np.array([.2,.3,.4]);centers=np.vstack([x[np.arange(32)%3]])
        net=FaceNet(trend,centers,DEFAULTS)
        torch.testing.assert_close(net(torch.from_numpy(x)),torch.tensor(.2+x@trend[1:],dtype=torch.float32),atol=3e-8,rtol=0)
        self.assertGreater(float(net.positive_weight.abs().sum()),1)

    def test_both_geometries_receive_real_labels_and_move(self):
        r=run();d=r['model'].diagnostics(data()[0])
        self.assertGreater(d['positive_direction_motion'],1e-5)
        self.assertGreater(d['negative_direction_motion'],1e-5)
        self.assertGreater(d['mean_face_difference'],1e-4)
        self.assertGreater(sum(v>0 for v in d['positive_winner_counts']),8)
        self.assertGreater(float(r['model'].net.positive_weight.grad.abs().sum()),1e-7)
        self.assertGreater(float(r['model'].net.negative_weight.grad.abs().sum()),1e-7)

    def test_orientation_positive_set_and_linear_controls_are_real(self):
        x,y,p=data();a=run({'mechanism':'frozen_orientation'});d=a['model'].diagnostics(x)
        self.assertEqual(d['positive_direction_motion'],0);self.assertEqual(d['negative_direction_motion'],0)
        b=run({'mechanism':'positive_updates'});e=b['model'].diagnostics(x)
        self.assertGreater(e['positive_direction_motion'],1e-5);self.assertEqual(e['negative_direction_motion'],0)
        linear=run({'mechanism':'linear_only'});self.assertEqual(linear['model'].diagnostics(x)['mean_face_difference'],0)

    def test_query_parent_isolation_and_bitwise_reload(self):
        x,y,p=data();r=run();m=r['model'];q=x[:7].copy();a=q.copy();a[3:]=1e8
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],m.predict(a,p[:7])[:3])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:7,0])
        alternate=p[:7].copy();alternate[:,1]+=800
        np.testing.assert_array_equal(m.predict(q,alternate)[:,1],r['prediction'][:,1])
        r2=run(query=a)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,r2['model'].net.state_dict()[k],rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'faces.pt';m.save(f);loaded=FaceModel.load(f)
            np.testing.assert_array_equal(loaded.predict(q,p[:7]),r['prediction'])

    def test_inner_labels_only_choose_epochs_and_current_fit_rebuilt(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+50)
        self.assertEqual([v['training_normalized_physical_L1'] for v in a['curves']],[v['training_normalized_physical_L1'] for v in b['curves']])
        altered=y.copy();altered[:,1]=y[:,1]**1.4
        r=fit_predict({},x,altered,p,x[:7],p[:7],NAMES,42,selected_settings={'epochs':2})
        self.assertAlmostEqual(r['model'].center,float(np.median(np.log(altered[:,1]))))
        self.assertNotEqual(r['model'].scale,a['model'].scale)

    def test_zero_epoch_is_legal_learned_linear_initialization(self):
        x,y,p=data();r=run(epochs=0)
        self.assertEqual(r['selected_settings']['epochs'],0);self.assertEqual(r['curves'][0]['epoch'],0)
        self.assertEqual(r['model'].diagnostics(x)['mean_face_difference'],0)
        self.assertTrue(np.isfinite(r['prediction']).all());self.assertTrue((r['prediction']>0).all())

    def test_failclosed_budget_and_cancellation(self):
        x,y,p=data()
        for c in ({'mechanism':'unknown'},{'faces':64},{'teacher':True}):
            with self.assertRaises(ValueError):run(c)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,42,selected_settings={'epochs':2},callback=stop)

if __name__=='__main__':unittest.main()
