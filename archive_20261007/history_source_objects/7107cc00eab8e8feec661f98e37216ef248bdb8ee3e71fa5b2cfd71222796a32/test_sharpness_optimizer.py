import unittest
import torch
from warm_channel_coupling import robust_optimizer_step

class SharpnessOptimizerTests(unittest.TestCase):
    def test_zero_learning_rate_restores_parameter_after_adversarial_probe(self):
        m=torch.nn.Linear(1,1,bias=False);m.weight.data.fill_(1.)
        opt=torch.optim.SGD(m.parameters(),lr=0)
        robust_optimizer_step(m,opt,lambda:m(torch.ones(1,1)).square().mean(),'sharpness_aware')
        self.assertAlmostEqual(m.weight.item(),1.,places=6)
    def test_failure_during_second_probe_restores_parameter(self):
        m=torch.nn.Linear(1,1,bias=False);m.weight.data.fill_(1.);opt=torch.optim.SGD(m.parameters(),lr=0);calls=[]
        def closure():
            calls.append(1)
            if len(calls)==2:raise RuntimeError('probe failed')
            return m(torch.ones(1,1)).square().mean()
        with self.assertRaises(RuntimeError):robust_optimizer_step(m,opt,closure,'sharpness_aware')
        self.assertAlmostEqual(m.weight.item(),1.,places=6)
    def test_two_pass_step_updates_with_perturbed_gradient(self):
        m=torch.nn.Linear(1,1,bias=False);m.weight.data.fill_(.1);opt=torch.optim.SGD(m.parameters(),lr=.1)
        values=[]
        def closure():
            values.append(m.weight.item());return m(torch.ones(1,1)).square().mean()
        robust_optimizer_step(m,opt,closure,'sharpness_aware',radius=.02)
        self.assertEqual(len(values),2);self.assertGreater(values[1],values[0]);self.assertLess(m.weight.item(),.1)

if __name__=='__main__':unittest.main()
