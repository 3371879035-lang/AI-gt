import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

S = importlib.util.spec_from_file_location("joint_pc", Path(__file__).resolve().parents[1]/"joint_pc.py")
M = importlib.util.module_from_spec(S)
S.loader.exec_module(M)


class JointPCTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(713)
        self.x = rng.normal(size=(80, 8))
        self.y = np.column_stack([800*np.exp(.10*self.x[:, 0]-.06*self.x[:, 3]),
                                 130*np.exp(.12*self.x[:, 1]+.04*self.x[:, 4]*self.x[:, 6])])
        self.parent = np.column_stack([np.full(80, 800.), np.full(80, 130.)])
        self.names = [f"f{i}" for i in range(8)]

    def test_both_backbones_unrolled_task_gradients(self):
        for attention in (False, True):
            cfg = {"attention": attention, "dim": 8, "target_steps": 3}
            model = M.JointPredictiveCoding(cfg, self.names, 88)
            target = model.initialize(self.x, self.y)
            tx = torch.from_numpy(model.transform(self.x))
            model.network.train()
            out = model.network(tx)
            (out-torch.tensor(target)).square().mean().backward()
            grads = [p.grad for n, p in model.network.named_parameters() if "group_target_heads" in n]
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.network.parameters() if p.grad is not None))
            for k in (0, 1, 3):
                pred = model.predict_with_steps(self.x, steps=k)
                self.assertEqual(pred.shape, (80, 2))
                self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())

    def test_target_is_part_of_energy_and_is_updated(self):
        model = M.JointPredictiveCoding({"dim": 8}, self.names, 12)
        model.initialize(self.x, self.y)
        tx = torch.from_numpy(model.transform(self.x[:5]))
        net = model.network
        with torch.no_grad():
            for head in net.group_target_heads:
                head.bias[:] = torch.tensor([.4, -.3])
        z = net.encode(tx)
        zero = torch.zeros(5, 2)
        self.assertFalse(torch.equal(net.energy(tx, z, zero, z), net.energy(tx, z, zero+1, z)))
        p0 = model.predict_with_steps(self.x[:5], steps=0)
        p3, trajectory = model.predict_with_steps(self.x[:5], steps=3, diagnostics=True)
        self.assertGreater(np.abs(p0-p3).max(), .01)
        self.assertLess(trajectory[-1]["energy"], trajectory[0]["energy"])
        self.assertGreater(trajectory[-1]["latent_movement"], 0)

    def test_fixed_epoch_fit_no_query_labels_and_roundtrip(self):
        for attention in (False, True):
            cfg = {"attention": attention, "dim": 8, "target_steps": 3, "eval_every": 2, "lr": .01}
            result = M.fit_predict(cfg, self.x[:60], self.y[:60], None, self.x[60:], None,
                                   self.names, 77, selected_settings={"epochs": 4})
            model = result["model"]
            self.assertEqual(result["selected_settings"]["epochs"], 4)
            self.assertTrue(all("selection" not in row for row in result["curves"]))
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder)/"state.pt"
                model.save(file)
                loaded = M.JointPredictiveCoding.load(file)
                np.testing.assert_allclose(loaded.predict(self.x[60:]), result["prediction"], rtol=0, atol=0)
            for parameter in model.network.parameters():
                parameter.grad = None
            all_pred = model.predict(self.x[60:])
            one = model.predict(self.x[60:61])
            np.testing.assert_allclose(all_pred[:1], one, rtol=1e-5, atol=1e-4)
            self.assertTrue(all(p.grad is None for p in model.network.parameters()))

    def test_zero_epoch_parent_and_scalers_fit_only_train(self):
        cfg = {"origin": "parent", "dim": 8, "parent_context": True,
               "feature_groups": {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}}
        result = M.fit_predict(cfg, self.x[:60], self.y[:60], self.parent[:60], self.x[60:], self.parent[60:],
                              self.names, 90, selected_settings={"epochs": 0})
        np.testing.assert_allclose(result["prediction"], self.parent[60:], rtol=1e-6)
        np.testing.assert_allclose(result["model"].feature_mean[:8], self.x[:60].mean(0))
        self.assertEqual(result["curves"], [])

    def test_joint_update_is_partial_gradient_at_fixed_other_state(self):
        model = M.JointPredictiveCoding({"dim": 8}, self.names, 31)
        model.initialize(self.x, self.y)
        net = model.network
        with torch.no_grad():
            net.initial_head[-1].weight.normal_(0, .1)
            for head in net.group_target_heads:
                head.weight.normal_(0, .1)
        x = torch.from_numpy(model.transform(self.x[:6]))
        net.eval()
        anchor = net.encode(x).detach()
        state = anchor.clone().requires_grad_(True)
        target = net.initial_head(anchor.flatten(1)).detach().requires_grad_(True)
        dz, dt = torch.autograd.grad(net.energy(x, state, target, anchor).sum(), (state, target))
        expected_target = (target-net.target_step*dt).detach()
        net.train()
        actual_target = net.infer(x, steps=1)
        torch.testing.assert_close(actual_target.detach(), expected_target, rtol=1e-5, atol=1e-6)
        trained_forward = net.infer(x, steps=3).detach()
        net.eval()
        with torch.no_grad():
            inference_forward = net.infer(x, steps=3)
        torch.testing.assert_close(trained_forward, inference_forward, rtol=1e-5, atol=1e-6)

    def test_internal_selection_and_actual_short_learning(self):
        cfg = {"dim": 8, "max_epochs": 12, "min_epochs": 4, "eval_every": 2, "lr": .01}
        result = M.fit_predict(cfg, self.x[:60], self.y[:60], None, self.x[60:], None,
                              self.names, 19, selection_y=self.y[60:])
        initial = result["curves"][0]["selection_objective"]
        final = M.metric(self.y[60:], result["prediction"])
        self.assertLess(.5*(final["wmape_iron"]+final["wmape_time"]), initial)
        self.assertGreater(result["selected_settings"]["epochs"], 0)


if __name__ == "__main__":
    unittest.main()
