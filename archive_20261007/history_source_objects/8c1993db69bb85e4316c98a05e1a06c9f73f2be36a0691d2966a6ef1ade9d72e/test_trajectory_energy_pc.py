import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import tempfile
import numpy as np
import torch
from trajectory_energy_pc import time_trajectory_loss, fit_predict, TrajectoryEnergyPC


class TrajectoryTests(unittest.TestCase):
    def test_intermediate_target_regret_is_penalized(self):
        parent=torch.tensor([[500.,100.]]);truth=torch.tensor([[9999.,101.]])
        scale=torch.tensor([.1,.1]);good=[torch.tensor([[0.,v]]) for v in (0.,.04,.08,.1)]
        bad=[torch.tensor([[0.,v]]) for v in (0.,-.1,.2,.1)]
        self.assertGreater(float(time_trajectory_loss(bad,parent,truth,scale,100.,'anytime_alignment')),
                           float(time_trajectory_loss(good,parent,truth,scale,100.,'anytime_alignment')))
        self.assertEqual(float(time_trajectory_loss(good,parent,truth,scale,100.,'final_time')),0.)

    def fixture(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(32,21));x[:,0]=np.arange(32)%2
        names=['spout_no']+[f'expert_{i:02d}_contrast' for i in range(19)]+['actual_baseline_contrast']
        p=np.tile([500.,120.],(32,1));y=p*(1+.03*x[:,1:3]);c={'attention':True,'trajectory_supervision':'anytime_alignment'}
        return x,y,p,names,c

    def test_query_independent_fit_and_restore(self):
        x,y,p,names,c=self.fixture();fixed={'epochs':4,**c}
        a=fit_predict(c,x,y,p,x[:7],p[:7],names,4,selected_settings=fixed)
        b=fit_predict(c,x,y,p,-x[:7],p[:7],names,4,selected_settings=fixed)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:7,0])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'m.pt';a['model'].save(path)
            np.testing.assert_array_equal(a['prediction'],TrajectoryEnergyPC.load(path).predict(x[:7],p[:7]))
        with self.assertRaises(ValueError):fit_predict(c,x,y,p,x[:7],p[:7],names,4,selected_settings=fixed,selection_y=y[:7])

    def test_every_step_supervised_graph_reaches_target_network(self):
        x,y,p,names,c=self.fixture();m=TrajectoryEnergyPC({**c,'readout':'unrolled'},names,7)
        tx=m.initialize(x,y,p)
        path=m.training_path(tx);self.assertEqual(len(path),4)
        loss=time_trajectory_loss(path,torch.tensor(p,dtype=torch.float32),torch.tensor(y,dtype=torch.float32),torch.tensor(m.residual_scale,dtype=torch.float32),m.mean_y[1],'anytime_alignment')
        loss.backward();self.assertGreater(float(m.net.target[-1].weight.grad.abs().sum()),0.)


if __name__=='__main__':unittest.main()
