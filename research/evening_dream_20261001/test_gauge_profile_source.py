"""Meaningful algebra checks for contribution-coordinate invariance."""
import torch,unittest
from gauge_profile_source import centered_profile
class Checks(unittest.TestCase):
    def test_channel_constants_cancel(self):
        x=torch.tensor([[1.,2.],[-2.,3.]])
        fn=lambda a:torch.stack((a[:,0]**2,a[:,1],a[:,0]*a[:,1]+2*a[:,0]+3*a[:,1]),1)
        bias=torch.tensor([100.,200.,300.])
        torch.testing.assert_close(centered_profile(x,fn,2,[(0,1)]),centered_profile(x,lambda a:fn(a)+bias,2,[(0,1)]),rtol=0,atol=0)
    def test_pair_main_effects_are_removed(self):
        x=torch.tensor([[1.,2.],[-2.,3.]])
        fn=lambda a:torch.stack((a[:,0]**2,a[:,1],a[:,0]*a[:,1]+2*a[:,0]+3*a[:,1]),1)
        torch.testing.assert_close(centered_profile(x,fn,2,[(0,1)])[:,2],x[:,0]*x[:,1],rtol=0,atol=0)
        torch.testing.assert_close(centered_profile(torch.zeros_like(x),fn,2,[(0,1)]),torch.zeros((2,3)),rtol=0,atol=0)
if __name__=='__main__':unittest.main(verbosity=2)
