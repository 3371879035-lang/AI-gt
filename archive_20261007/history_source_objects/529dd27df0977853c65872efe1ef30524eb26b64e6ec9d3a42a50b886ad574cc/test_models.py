"""Mechanism and deployment-consistency checks, runnable with unittest."""

import importlib.util
from pathlib import Path
import unittest

import torch


SOURCE = Path(__file__).resolve().parents[1] / "models.py"
SPEC = importlib.util.spec_from_file_location("overnight_structural_models", SOURCE)
MODELS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODELS)


class StructuralModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7128)
        self.x = torch.randn(16, 12)
        self.y = torch.stack([self.x[:, 0] * self.x[:, 4], self.x[:, 2] - self.x[:, 8]], dim=1)

    def test_shapes_finite_and_gradients(self):
        for family in ("linear", "t2_interaction", "field_attention_pc", "predictive_coding", "conditional_experts"):
            with self.subTest(family=family):
                model = MODELS.make_model({"family": family, "dropout": 0.0}, 12)
                pred = model(self.x)
                self.assertEqual(pred.shape, (16, 2))
                self.assertTrue(torch.isfinite(pred).all())
                loss = (pred - self.y).square().mean() + .01 * model.auxiliary_loss()
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_same_checkpoint_zero_step_and_deployment(self):
        for family in ("field_attention_pc", "predictive_coding"):
            with self.subTest(family=family):
                model = MODELS.make_model({"family": family, "dropout": 0.0, "pc_steps": 3}, 12).eval()
                normal = model(self.x)
                with torch.no_grad():
                    deployed = model(self.x)
                    explicit = model.forward_with_steps(self.x, 3)
                    zero = model.forward_with_steps(self.x, 0)
                # Torch attention uses a fused no-grad CPU kernel; roundoff
                # can differ while the model and inference rule are identical.
                torch.testing.assert_close(normal.detach(), deployed, atol=1e-6, rtol=1e-5)
                self.assertTrue(torch.equal(deployed, explicit))
                self.assertGreater((zero - deployed).abs().max().item(), 1e-5)
                self.assertTrue(torch.isfinite(zero).all())

    def test_pc_steps_do_not_change_parameters_or_initialization(self):
        for family in ("field_attention_pc", "predictive_coding"):
            with self.subTest(family=family):
                torch.manual_seed(99)
                zero = MODELS.make_model({"family": family, "pc_steps": 0}, 12)
                torch.manual_seed(99)
                three = MODELS.make_model({"family": family, "pc_steps": 3}, 12)
                self.assertEqual(zero.parameter_count(), three.parameter_count())
                for name, value in zero.state_dict().items():
                    self.assertTrue(torch.equal(value, three.state_dict()[name]), name)

    def test_pc_decoder_gets_task_gradient_without_auxiliary_loss(self):
        # The task objective alone trains the inference mechanism; a decreased
        # reconstruction objective is not being used as a task-score surrogate.
        for family in ("field_attention_pc", "predictive_coding"):
            with self.subTest(family=family):
                model = MODELS.make_model({"family": family, "dropout": 0.0}, 12)
                (model(self.x) - self.y).square().mean().backward()
                decoders = [(n, p) for n, p in model.named_parameters() if "decoder" in n]
                self.assertTrue(decoders)
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in decoders))

    def test_field_identity_is_preserved(self):
        model = MODELS.make_model({"family": "field_attention_pc", "dropout": 0.0, "raw_skip": False}, 12).eval()
        with torch.no_grad():
            initial = model(self.x)
            reordered = model(self.x.flip(1))
        self.assertGreater((initial - reordered).abs().max().item(), 1e-5)

    def test_group_partition_and_inputs_are_validated(self):
        for family in ("t2_interaction", "predictive_coding"):
            with self.assertRaises(ValueError):
                MODELS.make_model({"family": family, "feature_groups": [[0, 1], [1, 2]]}, 3)
            model = MODELS.make_model({"family": family, "feature_groups": {"a": [2, 0], "b": [1]}}, 3)
            self.assertEqual(model(torch.zeros(2, 3)).shape, (2, 2))
            with self.assertRaises(ValueError):
                model(torch.zeros(2, 4))

    def test_product_model_can_learn_an_interaction(self):
        # A bounded synthetic smoke check, not competition validation.
        torch.manual_seed(61)
        x = torch.randn(192, 6)
        y = torch.stack([x[:, 0] * x[:, 3], x[:, 1] * x[:, 4] + .3 * x[:, 2]], dim=1)
        model = MODELS.make_model({"family": "t2_interaction", "rank": 4, "hidden": 16}, 6)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.001)
        first = (model(x) - y).square().mean().item()
        for _ in range(100):
            optimizer.zero_grad()
            loss = (model(x) - y).square().mean()
            loss.backward()
            optimizer.step()
        final = (model(x) - y).square().mean().item()
        self.assertLess(final, .20 * first)

    def test_conditional_and_constant_gates_share_parameter_initialization(self):
        torch.manual_seed(913)
        conditional = MODELS.make_model({"family": "conditional_experts"}, 12)
        torch.manual_seed(913)
        constant = MODELS.make_model({"family": "conditional_experts", "gate_constant": True}, 12)
        self.assertEqual(conditional.parameter_count(), constant.parameter_count())
        for name, value in conditional.state_dict().items():
            self.assertTrue(torch.equal(value, constant.state_dict()[name]), name)
        conditional_weights = conditional.mixture_weights(self.x)
        constant_weights = constant.mixture_weights(self.x)
        self.assertEqual(conditional_weights.shape, (16, 2, 3))
        torch.testing.assert_close(conditional_weights.sum(dim=-1), torch.ones(16, 2))
        self.assertGreater(conditional_weights.std(dim=0).max().item(), 1e-5)
        self.assertTrue(torch.equal(constant_weights, constant_weights[:1].expand_as(constant_weights)))

    def test_continuous_mixture_uses_both_task_gates_and_all_experts(self):
        model = MODELS.make_model({"family": "conditional_experts"}, 12)
        prediction = model(self.x)
        (prediction - self.y).square().mean().backward()
        for gate in model.task_gates:
            self.assertIsNotNone(gate[-1].weight.grad)
            self.assertGreater(gate[-1].weight.grad.abs().sum().item(), 0)
        for expert_heads in model.expert_task_heads:
            for head in expert_heads:
                self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            deployed = model(self.x)
        torch.testing.assert_close(deployed, prediction.detach(), atol=0, rtol=0)

    def test_zero_initialization_preserves_parent_and_can_learn(self):
        for family in ("linear", "t2_interaction", "field_attention_pc", "predictive_coding", "conditional_experts"):
            with self.subTest(family=family):
                model = MODELS.make_model({"family": family, "dropout": 0., "zero_init_output": True}, 12)
                initial = model(self.x)
                self.assertTrue(torch.equal(initial, torch.zeros_like(initial)))
                if hasattr(model, "forward_with_steps"):
                    for steps in (0, 3, 5):
                        self.assertTrue(torch.equal(model.forward_with_steps(self.x, steps), initial))
                optimizer = torch.optim.SGD(model.parameters(), lr=.1)
                (model(self.x) - self.y).square().mean().backward()
                optimizer.step()
                self.assertGreater(model(self.x).abs().max().item(), 1e-6)

    def test_task_only_pc_gradient_recovers_after_zero_output_warmup(self):
        for family in ("field_attention_pc", "predictive_coding"):
            with self.subTest(family=family):
                model = MODELS.make_model({"family": family, "dropout": 0., "zero_init_output": True}, 12)
                optimizer = torch.optim.SGD(model.parameters(), lr=.1)
                for _ in range(2):
                    optimizer.zero_grad()
                    (model(self.x) - self.y).square().mean().backward()
                    optimizer.step()
                decoder_gradients = [p.grad for n, p in model.named_parameters() if "decoder" in n]
                self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in decoder_gradients))


if __name__ == "__main__":
    unittest.main()
