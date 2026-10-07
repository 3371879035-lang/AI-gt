import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("teacher_energy", Path(__file__).resolve().parents[1]/"teacher_energy.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


class TeacherEnergyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(931)
        self.x = rng.normal(size=(64, 8))
        self.parent = np.column_stack([800*np.exp(.12*self.x[:, 0]),
                                       130*np.exp(.1*self.x[:, 1]-.04*self.x[:, 4])])
        self.y = self.parent*np.exp(rng.normal(0, .02, (64, 2)))
        self.names = [f"f{i}" for i in range(8)]
        self.cfg = {"family": "teacher_energy", "dim": 8, "attention": True,
                    "target_steps": 3, "eval_every": 1, "lr": .01, "batch_size": 64}

    def fit(self, cfg=None, **kwargs):
        return M.fit_predict(cfg or self.cfg, self.x[:48], self.y[:48], self.parent[:48],
                             self.x[48:], self.parent[48:], self.names, 77, **kwargs)

    def test_force_matching_supervises_energy_curvature_and_heads(self):
        model = M.TeacherEnergyCoding(self.cfg, self.names, 77)
        model.initialize(self.x[:48], self.y[:48])
        # Energy follows distillation: group heads have learned nonzero weights.
        # A zero-output initialization correctly blocks encoder forces until then.
        with torch.no_grad():
            for head in model.network.group_target_heads:
                head.weight.normal_(0, .03)
        tx = torch.from_numpy(model.transform(self.x[:48]))
        teacher = torch.from_numpy(model.teacher_coordinates(self.parent[:48], 48))
        loss = model.network.teacher_force_loss(tx, teacher, torch.Generator().manual_seed(4))
        loss.backward()
        for fragment in ("precision_head", "group_target_heads", "encoders", "decoders"):
            grads = [p.grad for n, p in model.network.named_parameters() if fragment in n and p.grad is not None]
            self.assertTrue(any(g.abs().sum() > 0 for g in grads), fragment)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.network.parameters() if p.grad is not None))

    def test_three_phase_fixed_refit_and_save_roundtrip(self):
        settings = {"distill_epochs": 3, "energy_epochs": 3, "epochs": 3}
        result = self.fit(selected_settings=settings)
        self.assertEqual(result["selected_iterations"], 9)
        self.assertEqual({r["phase"] for r in result["curves"]}, {"distill", "energy", "physical"})
        self.assertTrue(all("selection_objective" not in r for r in result["curves"]))
        model = result["model"]
        np.testing.assert_allclose(model.feature_mean, self.x[:48].mean(0))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"model.pt"
            model.save(path)
            restored = M.TeacherEnergyCoding.load(path)
            np.testing.assert_array_equal(restored.predict(self.x[48:], self.parent[48:]), result["prediction"])
        for p in model.network.parameters():
            p.grad = None
        for k in (0, 1, 3):
            pred, trajectory = model.predict_with_steps(self.x[48:], self.parent[48:], k, True)
            self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
            self.assertEqual(len(trajectory), k+1)
        self.assertTrue(all(p.grad is None for p in model.network.parameters()))
        self.assertGreater(np.abs(model.predict_with_steps(self.x[48:], steps=3)-model.predict_with_steps(self.x[48:], steps=0)).max(), 1e-5)

    def test_fixed_refit_ignores_selection_labels_and_query_teacher_values(self):
        settings = {"distill_epochs": 2, "energy_epochs": 2, "epochs": 2}
        a = self.fit(selected_settings=settings)
        b = M.fit_predict(self.cfg, self.x[:48], self.y[:48], self.parent[:48], self.x[48:],
                          self.parent[48:]*2, self.names, 77, selected_settings=settings,
                          selection_y=np.full_like(self.y[48:], np.nan))
        np.testing.assert_array_equal(a["prediction"], b["prediction"])
        self.assertEqual(a["curves"], b["curves"])

    def test_ordinary_distill_control_has_no_energy_phase(self):
        cfg = dict(self.cfg, teacher_mode="distill", target_steps=0)
        a = self.fit(cfg, selected_settings={"distill_epochs": 3, "energy_epochs": 0, "epochs": 0})
        self.assertTrue(all(r["phase"] == "distill" for r in a["curves"]))
        with self.assertRaises(ValueError):
            self.fit(cfg, selected_settings={"distill_epochs": 1, "energy_epochs": 1, "epochs": 0})

    def test_inner_selection_freezes_each_phase_and_short_learning(self):
        cfg = dict(self.cfg, max_distill_epochs=6, max_energy_epochs=3, max_epochs=3)
        result = self.fit(cfg, selection_y=self.y[48:])
        settings = result["selected_settings"]
        self.assertGreater(settings["distill_epochs"], 0)
        self.assertGreater(result["selected_iterations"], 0)
        distill_rows = [r for r in result["curves"] if r["phase"] == "distill"]
        self.assertLess(min(r["selection_objective"] for r in distill_rows), distill_rows[0]["selection_objective"])
        replay = self.fit(selected_settings=settings)
        np.testing.assert_array_equal(replay["prediction"], result["prediction"])

    def test_fail_closed_teacher_and_phase_contract(self):
        with self.assertRaises(ValueError):
            self.fit(selected_settings={"epochs": 3})
        with self.assertRaises(ValueError):
            self.fit(dict(self.cfg, origin="parent"), selected_settings={"distill_epochs": 0, "energy_epochs": 0, "epochs": 0})
        with self.assertRaises(ValueError):
            M.fit_predict(self.cfg, self.x[:48], self.y[:48], None, self.x[48:], self.parent[48:],
                          self.names, 77, selected_settings={"distill_epochs": 0, "energy_epochs": 0, "epochs": 0})


if __name__ == "__main__":
    unittest.main()
