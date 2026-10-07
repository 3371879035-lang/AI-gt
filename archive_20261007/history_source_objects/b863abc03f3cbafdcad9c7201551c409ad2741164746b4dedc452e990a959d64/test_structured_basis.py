import unittest
import torch
import models


class StructuredBasisTests(unittest.TestCase):
    def test_inference_gradient_and_checkpoint(self):
        torch.set_num_threads(1)
        x=torch.randn(12,6)
        for attention in (False,True):
            torch.manual_seed(12)
            config={"family":"structured_basis_pc","signal_indices":[0,2,3],"signal_pairs":[[0,4],[2,5]],"use_attention":attention,"pc_steps":3}
            model=models.make_model(config,6).eval()
            y=model(x)
            y.square().mean().backward()
            self.assertGreater(model.decoder_weight.grad.abs().sum().item(),0.)
            with torch.no_grad():
                explicit=model.forward_with_steps(x,3)
                torch.testing.assert_close(y.detach(),explicit,atol=1e-6,rtol=1e-5)
                singles=torch.cat([model(x[i:i+1]) for i in range(len(x))])
                torch.testing.assert_close(explicit,singles,atol=1e-6,rtol=1e-5)
            config["zero_init_output"]=True
            zero=models.make_model(config,6)
            self.assertTrue(torch.equal(zero(x),torch.zeros(12,2)))
            for _ in range(2):
                loss=(zero(x)-torch.randn(12,2)).square().mean()
                zero.zero_grad();loss.backward()
                with torch.no_grad():
                    for p in zero.parameters():
                        if p.grad is not None:p.add_(p.grad,alpha=-.01)
            self.assertGreater(zero.decoder_weight.grad.abs().sum().item(),0.)

if __name__=='__main__':unittest.main()
