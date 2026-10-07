"""A component can improve alone while worsening the final ensemble."""
import unittest
import torch
from warm_channel_coupling import physical_training_loss


class CompositionObjectiveTests(unittest.TestCase):
    def test_component_and_composition_can_require_opposite_updates(self):
        expert=torch.tensor([90.],requires_grad=True)
        truth=torch.tensor([100.]);parent=torch.tensor([110.]);original=expert.detach().clone()
        separate=physical_training_loss(expert,original,parent,truth,.05,100.,'expert_lad')
        g1=torch.autograd.grad(separate,expert,retain_graph=True)[0]
        joined=physical_training_loss(expert,original,parent,truth,.05,100.,'composition_lad')
        g2=torch.autograd.grad(joined,expert)[0]
        self.assertLess(g1.item(),0);self.assertGreater(g2.item(),0)

    def test_correcting_component_alone_is_not_a_free_gain(self):
        truth=torch.tensor([100.]);original=torch.tensor([90.]);parent=torch.tensor([110.])
        initial=physical_training_loss(original,original,parent,truth,.05,100.,'composition_lad')
        changed=physical_training_loss(truth,original,parent,truth,.05,100.,'composition_lad')
        self.assertGreater(changed.item(),initial.item())

    def test_training_objective_requires_explicit_valid_identity(self):
        t=torch.tensor([1.])
        with self.assertRaises(ValueError):physical_training_loss(t,t,t,t,1.,1.,'unknown')

if __name__=='__main__':unittest.main()
