"""Factor geometry/control gates and bounded real-data training smoke tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE.parents[1]
SPEC = importlib.util.spec_from_file_location("factor_pc", SOURCE/"factor_pc.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class FactorPCTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(713)
        self.x = rng.normal(size=(80, 8))
        common = .10*self.x[:, 0]-.06*self.x[:, 3]
        contrast = .02*self.x[:, 1]
        self.y = np.column_stack([800*np.exp(common+contrast), 130*np.exp(common-contrast)])
        self.parent = np.column_stack([np.full(80, 800.), np.full(80, 130.)])
        self.names = [f"f{i}" for i in range(8)]

    def test_invertibility_train_geometry_and_scale_floor(self):
        for origin in ("independent", "parent"):
            for basis in ("identity", "common_contrast", "pca"):
                model = M.FactorPredictiveCoding({"dim": 8, "origin": origin, "factor_basis": basis}, self.names, 13)
                factors = model.initialize(self.x[:60], self.y[:60], self.parent[:60])
                np.testing.assert_allclose(model.to_factors(self.y[:60], self.parent[:60]), factors, atol=3e-7)
                physical = model._physical_tensor(torch.from_numpy(factors), torch.tensor(self.parent[:60], dtype=torch.float32))
                np.testing.assert_allclose(physical.detach().numpy(), self.y[:60], rtol=1e-6)
                np.testing.assert_allclose(model.factor_rotation.T @ model.factor_rotation, np.eye(2), atol=1e-12)
                self.assertTrue((model.factor_scale >= .1).all())
                fitted = model.factor_covariance.copy()
                model.predict(self.x[60:]*999, self.parent[60:])
                np.testing.assert_array_equal(model.factor_covariance, fitted)
                raw = np.log(self.y[:60]/self.parent[:60]) if origin == "parent" else np.log(self.y[:60])
                standardized = ((raw-model.target_location)/model.target_scale).astype(np.float32).astype(float)
                np.testing.assert_allclose(fitted, np.cov(standardized, rowvar=False, bias=True), atol=1e-12)
        constant = np.column_stack([self.y[:, 0], self.y[:, 0]/6])
        model = M.FactorPredictiveCoding({"dim": 8}, self.names, 4)
        model.initialize(self.x, constant)
        self.assertAlmostEqual(model.factor_scale[1], .1)

    def test_identity_is_exact_original_training_control(self):
        cfg = {"dim": 8, "target_steps": 3, "eval_every": 2, "lr": .005,
               "factor_basis": "identity", "scale_factors": False}
        args = (cfg, self.x[:60], self.y[:60], None, self.x[60:], None, self.names, 77)
        factor = M.fit_predict(*args, selected_settings={"epochs": 4})
        original = M.joint.fit_predict(*args, selected_settings={"epochs": 4})
        np.testing.assert_array_equal(factor["prediction"], original["prediction"])
        for name, value in factor["model"].state_dict().items():
            torch.testing.assert_close(value, original["model"].state_dict()[name], rtol=0, atol=0)

    def test_attention_and_unrolled_physical_gradients(self):
        for attention in (False, True):
            model = M.FactorPredictiveCoding({"dim": 8, "attention": attention}, self.names, 18)
            model.initialize(self.x, self.y)
            model.network.train()
            coordinates = model.network(torch.from_numpy(model.transform(self.x)))
            physical = model._physical_tensor(coordinates)
            loss = ((physical-torch.tensor(self.y, dtype=torch.float32)).abs()/physical.new_tensor(model.train_mean_y)).mean()
            loss.backward()
            grads = [p.grad for n, p in model.network.named_parameters() if "group_target_heads" in n]
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.network.parameters() if p.grad is not None))

    def test_steps_save_load_and_time_only_iron_exact(self):
        for attention in (False, True):
            cfg = {"dim": 8, "attention": attention, "origin": "parent", "parent_context": True,
                   "task_weights": [0, 1], "eval_every": 2,
                   "feature_groups": {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}}
            result = M.fit_predict(cfg, self.x[:60], self.y[:60], self.parent[:60], self.x[60:], self.parent[60:],
                                   self.names, 77, selected_settings={"epochs": 4})
            model = result["model"]
            self.assertTrue(all("selection" not in row for row in result["curves"]))
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder)/"factor.pt"
                model.save(file)
                loaded = M.FactorPredictiveCoding.load(file)
                for steps in (0, 1, 3):
                    pred, diagnostics = model.predict_with_steps(self.x[60:], self.parent[60:], steps, True)
                    self.assertEqual(len(diagnostics), steps+1)
                    self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
                    np.testing.assert_array_equal(pred[:, 0], self.parent[60:, 0])
                    np.testing.assert_array_equal(loaded.predict_with_steps(self.x[60:], self.parent[60:], steps), pred)
                    np.testing.assert_allclose(pred[:1], model.predict_with_steps(self.x[60:61], self.parent[60:61], steps), rtol=1e-5)
            for parameter in model.network.parameters():
                parameter.grad = None
            model.predict(self.x[60:], self.parent[60:])
            self.assertTrue(all(parameter.grad is None for parameter in model.network.parameters()))

    def test_selection_and_refit_contract(self):
        cfg = {"dim": 8, "max_epochs": 6, "eval_every": 2, "lr": .01}
        result = M.fit_predict(cfg, self.x[:60], self.y[:60], None, self.x[60:], None,
                               self.names, 19, selection_y=self.y[60:])
        chosen = result["selected_settings"]
        observed = {row["epoch"] for row in result["curves"]}
        self.assertIn(chosen["epochs"], observed)
        expected = min(row["selection_objective"] for row in result["curves"])
        metric = M.metric(self.y[60:], result["prediction"])
        self.assertAlmostEqual(.5*(metric["wmape_iron"]+metric["wmape_time"]), expected)
        with self.assertRaisesRegex(ValueError, "factor_basis"):
            M.fit_predict({**cfg, "factor_basis": "identity"}, self.x[:60], self.y[:60], None,
                          self.x[60:], None, self.names, 19, selected_settings=chosen)
        with self.assertRaisesRegex(ValueError, "selection"):
            M.fit_predict(cfg, self.x[:60], self.y[:60], None, self.x[60:], None, self.names, 19)

    def test_real_official_training_rows_short_fit(self):
        # Bounded smoke, not a score experiment. Both arrays are inside the
        # official 2754-row training corpus; this is the existing dev0 inner
        # train/select partition. The provided teacher uses legal inner OOF.
        data = np.load(SOURCE/"data/dataset.npz", allow_pickle=False)
        bundle = np.load(SOURCE/"data/parents/dev0/predictions.npz", allow_pickle=False)
        train, query = bundle["selection_train_idx"], bundle["selection_valid_idx"]
        self.assertEqual(len(data["X"]), 2754)
        self.assertEqual(len(set(train) & set(query)), 0)
        cfg = {"dim": 8, "attention": True, "origin": "parent", "parent_context": True,
               "task_weights": [0, 1], "max_epochs": 2, "eval_every": 1, "batch_size": 256}
        result = M.fit_predict(cfg, data["X"][train], data["y"][train], bundle["selection_train_oof"],
                               data["X"][query], bundle["selection_valid_pred"], data["names"].tolist(), 261001,
                               selection_y=data["y"][query])
        self.assertEqual(len(result["curves"]), 3)
        self.assertTrue(all(np.isfinite(row["train_objective"]["loss"]) for row in result["curves"][1:]))
        np.testing.assert_array_equal(result["prediction"][:, 0], bundle["selection_valid_pred"][:, 0])
        print(json.dumps({"factor_pc_smoke": "LOCAL ONLY; 2 epochs; not efficacy evidence", "train_rows": len(train),
            "selection_rows": len(query), "selected": result["selected_settings"],
            "factor_scale": result["model"].factor_scale.tolist(),
            "raw_coordinate_correlation": float(np.corrcoef(np.log(data["y"][train]).T)[0, 1]),
            "selection_curve": [row["selection_objective"] for row in result["curves"]]}, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
