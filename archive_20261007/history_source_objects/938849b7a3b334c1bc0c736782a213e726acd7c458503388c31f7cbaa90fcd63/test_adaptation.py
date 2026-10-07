"""Independent CPU engineering checks; no research, files, loader, or scorer.

The synthetic terminal fixtures below deliberately construct the old step6000
schema and nonzero AdamW moments. They did not perform 6000 SSL/head updates.
Only the few explicitly counted synthetic adaptation updates are executed.
Run only with D:\\python\\python.exe -X utf8 -B test_adaptation.py.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import unittest

import numpy as np
import torch

import feature_model as model
import adaptation_engine as engine


def sha(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def runtime_state(rep, head):
    modes, flags, grads = {}, {}, {}
    for prefix, net in (("representation", rep), ("head", head)):
        modes.update({prefix + "." + n: bool(m.training)
                      for n, m in net.named_modules()})
        for name, parameter in net.named_parameters():
            key = prefix + "." + name
            flags[key] = bool(parameter.requires_grad)
            grads[key] = (None if parameter.grad is None else
                          parameter.grad.detach().clone())
    return {"module_training_modes": modes, "parameter_requires_grad": flags,
            "parameter_grads": grads}


def fixture(parent_arm="marginal_ssl_frozen"):
    """Construct a nontrivial, explicitly synthetic parent without old drivers."""
    seed = 713
    generator = torch.Generator().manual_seed(10403)
    x = torch.randn(139, 22, generator=generator, dtype=torch.float64)
    x[:, 21] = torch.arange(len(x)) % 2
    y = torch.stack((950 + 45*x[:, 0] + 12*x[:, 2],
                     155 + 8*x[:, 1] + 3*x[:, 3]), 1)
    ids = tuple("SYNTHETIC_%04d" % i for i in range(len(x)))
    id_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    old_binding = {"freeze_sha256": sha("synthetic old freeze"),
                   "source_sha256": sha("synthetic old source bundle"),
                   "packet_sha256": model.tensor_hash(x),
                   "scope": "synthetic_engineering_only",
                   "ordered_FIT_ids_sha256": id_hash}
    torch.manual_seed(seed)
    rep = model.FeatureRepresentation(x)
    for parameter in rep.parameters():
        parameter.requires_grad_(False)
    rep.eval()
    torch.manual_seed(seed + 300)
    head = model.PhysicalHead(y)
    with torch.no_grad():
        head.linear.weight.copy_(torch.randn(head.linear.weight.shape,
                                              generator=generator)*.025)
        head.linear.bias.copy_(torch.tensor([.02, -.03]))
    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001,
                           foreach=False, fused=False)
    for index, parameter in enumerate(head.parameters()):
        opt.state[parameter] = {"step": torch.tensor(6000., dtype=torch.float32),
                                "exp_avg": torch.full_like(parameter, .003*(index+1)),
                                "exp_avg_sq": torch.full_like(parameter, .007*(index+1))}
        parameter.grad = torch.full_like(parameter, .013*(index+1))
    row_rng = torch.Generator().manual_seed(seed+400)
    for _ in range(3):
        torch.randperm(len(x), generator=row_rng)
    global_rng = {"python": random.Random(418).getstate(),
                  "numpy": np.random.RandomState(419).get_state(),
                  "torch_cpu": torch.Generator().manual_seed(420).get_state(),
                  "torch_cuda": []}
    config = {"optimizer": "AdamW", "lr": .001, "weight_decay": .0001,
              "clip": 5., "batch_size": 128, "foreach": False, "fused": False}
    ssl_boundary = {"endpoint": 6000, "arm": parent_arm,
                    "binding": copy.deepcopy(old_binding), "seed": seed,
                    "fit_x_sha256": model.tensor_hash(x),
                    "model_sha256": model.state_hash(rep.state_dict()),
                    "complete_state_sha256": sha("synthetic SSL schema; not trained"),
                    "labels_used": False, "inner_used": False}
    session = {"schema": "feature_physical_head_complete_state_v1",
               "binding": old_binding, "arm": parent_arm, "seed": seed,
               "declared_head_ceiling": 20000, "step": 6000,
               "backward_calls": 6000, "fit_x_sha256": model.tensor_hash(x),
               "fit_y_sha256": model.tensor_hash(y), "fit_ids": ids,
               "ssl_boundary": ssl_boundary,
               "frozen_sha256": model.state_hash(rep.state_dict()),
               "representation": copy.deepcopy(rep.state_dict()),
               "head": copy.deepcopy(head.state_dict()),
               "optimizer": copy.deepcopy(opt.state_dict()),
               "row_rng": row_rng.get_state(), "rng": global_rng,
               "opt_config": config}
    study = {"proposal_sha256": sha("synthetic old proposal"),
             "source_bundle_sha256": old_binding["source_sha256"],
             "environment_sha256": sha("synthetic old environment"),
             "raw_coordinate_amendment_sha256": sha("synthetic coordinates"),
             "freeze_sha256": old_binding["freeze_sha256"]}
    scope = {"FIT_features_sha256": model.tensor_hash(x),
             "FIT_targets_sha256": model.tensor_hash(y),
             "ordered_FIT_ids_sha256": id_hash,
             "ordered_query_ids_sha256": sha("synthetic no query ids"),
             "query_features_sha256": sha("synthetic no query features")}
    sources = {name: sha("synthetic old " + name) for name in
               ("feature_model.py", "stage_engine.py", "packet_contract.py",
                "control_schema.py", "research_worker.py", "saved_audit.py")}
    sources["feature_model.py"] = "a6964a7dc4728b626ecb4dc4abbad6aef575d1e67b2cf559933545a052d53694"
    parent = {"schema": "feature_stage_worker_complete_state_v1",
              "study_binding": study, "scope_binding": scope,
              "intent": {"stage": "head", "scope": old_binding["scope"],
                         "arm": parent_arm, "seed": seed,
                         "simulation_only": True, "target_step": 6000},
              "source_hashes": sources, "session": session,
              "runtime_state": runtime_state(rep, head), "trace": [],
              "ledger": {"cumulative_updates": 6000,
                         "cumulative_backward_calls": 6000,
                         "segment_optimizer_steps": 6000,
                         "segment_backward_calls": 6000}}
    binding = {"proposal_sha256": engine.PROPOSAL_SHA256,
               "source_sha256": engine.source_bundle_hash(),
               "scope": old_binding["scope"],
               "FIT_features_sha256": model.tensor_hash(x),
               "FIT_targets_sha256": model.tensor_hash(y),
               "ordered_FIT_ids_sha256": id_hash,
               "parent_checkpoint_sha256": sha("synthetic terminal fixture, not a disk checkpoint"),
               "parent_complete_state_sha256": engine.tree_hash(parent),
               "original_study_binding": copy.deepcopy(study),
               "original_scope_binding": copy.deepcopy(scope),
               "parent_source_hashes": copy.deepcopy(sources)}
    return parent, x, y, ids, binding


class AdaptationEngineeringTests(unittest.TestCase):
    synthetic_updates_executed = 0
    engineering_optimizer_steps = 0
    engineering_backward_calls = 0
    numerical_observations = {}

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_initialized():
            raise RuntimeError("Independent engineering checks require uninitialized CUDA")
        cls.original_adamw_step = torch.optim.AdamW.step
        cls.original_tensor_backward = torch.Tensor.backward
        def observed_step(optimizer, *args, **kwargs):
            result = cls.original_adamw_step(optimizer, *args, **kwargs)
            cls.engineering_optimizer_steps += 1
            return result
        def observed_backward(tensor, *args, **kwargs):
            cls.engineering_backward_calls += 1
            return cls.original_tensor_backward(tensor, *args, **kwargs)
        torch.optim.AdamW.step = observed_step
        torch.Tensor.backward = observed_backward

    @classmethod
    def tearDownClass(cls):
        torch.optim.AdamW.step = cls.original_adamw_step
        torch.Tensor.backward = cls.original_tensor_backward

    def assertExact(self, left, right, path="root"):
        self.assertIs(type(left), type(right), path)
        if isinstance(left, torch.Tensor):
            self.assertEqual(left.dtype, right.dtype, path)
            self.assertEqual(left.device, right.device, path)
            self.assertEqual(left.shape, right.shape, path)
            self.assertTrue(torch.equal(left, right), path)
        elif isinstance(left, np.ndarray):
            self.assertEqual(left.dtype, right.dtype, path)
            self.assertEqual(left.shape, right.shape, path)
            self.assertTrue(np.array_equal(left, right), path)
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right), path)
            for key in left:
                self.assertExact(left[key], right[key], path+"."+str(key))
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right), path)
            for index, (a, b) in enumerate(zip(left, right)):
                self.assertExact(a, b, path+"["+str(index)+"]")
        else:
            self.assertEqual(left, right, path)

    def make(self, arm="marginal_tether", values=None, limit=8, kind="synthetic_fixture"):
        if values is None:
            values = fixture("identity_ssl_frozen" if arm.startswith("identity")
                             else "marginal_ssl_frozen")
        return engine.AdaptationSession(*values, arm,
            engineering_kind=kind, engineering_update_limit=limit)

    def update(self, session):
        result = session.update()
        type(self).synthetic_updates_executed += 1
        return result

    def test_tether_literal_scale_and_stopgrad(self):
        h = torch.tensor([[1., 2., -3.]*10+[4., 5.],
                          [-2., 4., 1.]*10+[7., -1.]], dtype=torch.float64,
                         requires_grad=True)
        reference = (h.detach()*0.7+1.1).requires_grad_(True)
        v0 = torch.tensor(1.7, dtype=torch.float64)
        actual = engine.functional_tether(h, reference, v0)
        expected = sum(float((h[i, j].detach()-reference[i, j].detach())**2)
                       for i in range(2) for j in range(32))/(2*32*1.7)
        self.assertEqual(actual.dtype, torch.float64)
        self.assertAlmostEqual(float(actual.detach()), expected, places=13)
        actual.backward()
        gradient = 2*(h.detach()-reference.detach())/(2*32*1.7)
        torch.testing.assert_close(h.grad, gradient, rtol=0, atol=1e-16)
        self.assertIsNone(reference.grad)
        exact_zero = engine.functional_tether(h, h.detach(), v0)
        self.assertEqual(float(exact_zero.detach()), 0.)
        h.grad = None
        exact_zero.backward()
        self.assertTrue(torch.equal(h.grad, torch.zeros_like(h)))
        for scale in (0., 1e-13, float("nan")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                engine.functional_tether(h, reference, torch.tensor(scale))

    def test_stage0_inheritance_cache_and_optimizer_augmentation(self):
        values = fixture()
        parent, x, _, _, _ = values
        before_parent = copy.deepcopy(parent)
        session = self.make(values=values)
        self.assertExact(parent, before_parent)
        self.assertEqual(session.step, 0)
        self.assertEqual(session.backward_calls, 0)
        self.assertExact(session.rep.state_dict(), parent["session"]["representation"])
        self.assertExact(session.head.state_dict(), parent["session"]["head"])
        self.assertExact(session.row_rng.get_state(), parent["session"]["row_rng"])
        self.assertEqual(session.head_parameter_names, ["head.linear.weight", "head.linear.bias"])
        self.assertEqual(session.encoder_parameter_names,
                         ["representation.encoder."+n for n, _ in session.rep.encoder.named_parameters()])
        old_opt = parent["session"]["optimizer"]
        new_opt = session.opt.state_dict()
        self.assertEqual(len(new_opt["param_groups"]), 2)
        self.assertExact({k: v for k, v in new_opt["param_groups"][0].items() if k != "param_names"},
                         old_opt["param_groups"][0])
        self.assertExact(new_opt["state"], old_opt["state"])
        self.assertTrue(all(p not in session.opt.state for p in session.rep.encoder.parameters()))
        expected_rep = model.FeatureRepresentation(x)
        expected_rep.load_state_dict(parent["session"]["representation"])
        expected_head = model.PhysicalHead(values[2])
        expected_head.load_state_dict(parent["session"]["head"])
        with torch.no_grad():
            expected_h = expected_rep.encode(x)
            expected_prediction = expected_head(expected_h)
            self.assertExact(session.reference_cache, expected_h)
            self.assertExact(session.predict(x), expected_prediction)
            variance = ((expected_h.double()-expected_h.double().mean(0))**2).mean()
            torch.testing.assert_close(torch.as_tensor(session.v0).double(), variance,
                                       rtol=0, atol=1e-14)
        self.assertTrue(all(not p.requires_grad and p.grad is None
                            for p in session.reference.parameters()))
        self.assertEqual(sum(p.numel() for p in session.parameters), 24354)

    def test_same_parent_pair_first_gradient_and_batches(self):
        values = fixture()
        tether = self.make("marginal_tether", values)
        plain = self.make("marginal_plain", values)
        self.assertExact(tether.rep.state_dict(), plain.rep.state_dict())
        self.assertExact(tether.head.state_dict(), plain.head.state_dict())
        self.assertExact(tether.opt.state_dict(), plain.opt.state_dict())
        self.assertExact(tether.row_rng.get_state(), plain.row_rng.get_state())
        self.assertExact(tether.reference_cache, plain.reference_cache)
        tether_initial = tether.snapshot()
        plain_initial = plain.snapshot()
        for key in ("arm", "lambda_weight"):
            tether_initial.pop(key)
            plain_initial.pop(key)
        self.assertExact(tether_initial, plain_initial)
        first_tether = self.update(tether)
        first_plain = self.update(plain)
        self.assertEqual(first_tether["batch_indices_sha256"], first_plain["batch_indices_sha256"])
        self.assertEqual(first_tether["physical_loss"], first_plain["physical_loss"])
        type(self).numerical_observations["stage0_minibatch_normalized_tether"] = first_tether["tether"]
        # The fixed cache was encoded as one whole-FIT batch, while training uses
        # a permuted minibatch. Float32 GEMM paths can differ below this bound.
        self.assertLessEqual(first_tether["tether"], 1e-12)
        second_tether = self.update(tether)
        second_plain = self.update(plain)
        self.assertEqual(second_tether["batch_indices_sha256"], second_plain["batch_indices_sha256"])
        self.assertGreater(second_tether["tether"], 0.)
        self.assertEqual(tether.step, plain.step)
        self.assertTrue(all(float(tether.opt.state[p]["step"]) == 6002
                            for p in tether.head.parameters()))
        self.assertTrue(all(float(tether.opt.state[p]["step"]) == 2
                            for p in tether.rep.encoder.parameters()))

    def test_lambda0_independent_physical_optimizer_oracle(self):
        values = fixture()
        parent, x, y, _, _ = values
        session = self.make("marginal_plain", values)
        rep = copy.deepcopy(session.rep)
        head = copy.deepcopy(session.head)
        for parameter in rep.encoder.parameters():
            parameter.requires_grad_(True)
        parameters = list(head.parameters()) + list(rep.encoder.parameters())
        opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001,
                               foreach=False, fused=False)
        opt.load_state_dict(copy.deepcopy(parent["session"]["optimizer"]))
        settings = {k: copy.deepcopy(v) for k, v in opt.param_groups[0].items()
                    if k not in ("params", "param_names")}
        opt.add_param_group(dict(settings, params=list(rep.encoder.parameters())))
        row_rng = torch.Generator()
        row_rng.set_state(parent["session"]["row_rng"])
        for _ in range(2):
            idx = torch.randperm(len(x), generator=row_rng)[:128]
            rep.train(); head.train(); opt.zero_grad(set_to_none=True)
            prediction = head(rep.encode(x[idx]))
            literal_mae = ((prediction.double()-y[idx]).abs()/head.units).mean()
            literal_mae.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.)
            opt.step()
            record = self.update(session)
            self.assertEqual(record["physical_loss"], float(literal_mae.detach()))
            self.assertEqual(record["batch_indices_sha256"], model.tensor_hash(idx))
            self.assertExact(session.rep.state_dict(), rep.state_dict())
            self.assertExact(session.head.state_dict(), head.state_dict())
            actual_opt = copy.deepcopy(session.opt.state_dict())
            for group in actual_opt["param_groups"]:
                group.pop("param_names", None)
            self.assertExact(actual_opt, opt.state_dict())

    def test_fixed_modules_cache_buffers_and_encoder_gradients(self):
        session = self.make()
        fixed = {"preprocessor": copy.deepcopy(session.rep.preprocessor.state_dict()),
                 "projection": copy.deepcopy(session.rep.projection.state_dict()),
                 "reference": copy.deepcopy(session.reference.state_dict()),
                 "cache": session.reference_cache.clone(),
                 "units": session.head.units.clone(),
                 "log_base": session.head.log_base.clone(), "v0": copy.deepcopy(session.v0)}
        self.update(session)
        self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any())
                            for p in session.rep.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in session.rep.projection.parameters()))
        self.assertTrue(all(p.grad is None for p in session.reference.parameters()))
        self.assertExact(session.rep.preprocessor.state_dict(), fixed["preprocessor"])
        self.assertExact(session.rep.projection.state_dict(), fixed["projection"])
        self.assertExact(session.reference.state_dict(), fixed["reference"])
        self.assertExact(session.reference_cache, fixed["cache"])
        self.assertExact(session.head.units, fixed["units"])
        self.assertExact(session.head.log_base, fixed["log_base"])
        self.assertExact(session.v0, fixed["v0"])

    def test_interrupted_resume_complete_state_and_next_batch(self):
        values = fixture()
        full = self.make(values=values)
        for _ in range(4):
            self.update(full)
        expected = full.snapshot()
        split = self.make(values=values)
        for _ in range(2):
            self.update(split)
        saved = split.snapshot()
        resumed = self.make(values=values)
        resumed.restore(saved)
        self.assertExact(resumed.snapshot(), saved)
        for _ in range(2):
            self.update(resumed)
        self.assertExact(resumed.snapshot(), expected)
        self.assertEqual(self.update(full)["batch_indices_sha256"],
                         self.update(resumed)["batch_indices_sha256"])
        self.assertExact(full.snapshot(), resumed.snapshot())

    def test_binding_parent_and_missing_optimizer_state_fail_closed(self):
        values = fixture()
        for change in ("FIT_features_sha256", "parent_complete_state_sha256",
                       "ordered_FIT_ids_sha256"):
            broken = list(copy.deepcopy(values))
            broken[4][change] = sha("changed "+change)
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError, RuntimeError)):
                self.make(values=tuple(broken))
        broken = list(copy.deepcopy(values))
        del broken[0]["session"]["optimizer"]["state"][0]["exp_avg"]
        broken[4]["parent_complete_state_sha256"] = engine.tree_hash(broken[0])
        with self.assertRaises((ValueError, KeyError, RuntimeError)):
            self.make(values=tuple(broken))
        broken = list(copy.deepcopy(values))
        broken[0]["session"]["step"] = 5999
        broken[4]["parent_complete_state_sha256"] = engine.tree_hash(broken[0])
        with self.assertRaises((ValueError, KeyError, RuntimeError)):
            self.make(values=tuple(broken))

    def test_resume_missing_state_or_mutated_fixed_cache_fail_closed(self):
        values = fixture()
        session = self.make(values=values)
        self.update(session)
        saved = session.snapshot()
        for key in ("optimizer", "row_rng", "reference_cache"):
            broken = copy.deepcopy(saved)
            del broken[key]
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError, RuntimeError)):
                self.make(values=values).restore(broken)
        broken = copy.deepcopy(saved)
        broken["reference_cache"][0, 0] += 1.
        with self.assertRaises((ValueError, KeyError, RuntimeError)):
            self.make(values=values).restore(broken)
        session.reference_cache[0, 0] += 1.
        with self.assertRaises((ValueError, KeyError, RuntimeError)):
            session.update()

    def test_rowwise_prediction_is_state_neutral(self):
        session = self.make()
        before = session.snapshot()
        x = session.fit_x[:7]
        with torch.no_grad():
            together = session.predict(x)
            separate = torch.cat([session.predict(row[None]) for row in x])
            perm = torch.tensor([5, 0, 2, 6, 3, 1, 4])
            permuted = session.predict(x[perm])[torch.argsort(perm)]
        type(self).numerical_observations["batch_vs_rowwise_prediction_max_absolute"] = float((together-separate).abs().max())
        type(self).numerical_observations["batch_vs_rowwise_prediction_max_relative"] = float(((together-separate).abs()/separate.abs()).max())
        type(self).numerical_observations["permutation_prediction_max_absolute"] = float((together-permuted).abs().max())
        type(self).numerical_observations["permutation_prediction_max_relative"] = float(((together-permuted).abs()/permuted.abs()).max())
        torch.testing.assert_close(together, separate, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(together, permuted, rtol=1e-6, atol=1e-6)
        self.assertExact(session.snapshot(), before)

    def test_archived_CUDA_rng_bytes_are_fixed_without_initialization(self):
        values = list(fixture())
        archive = [torch.arange(17, dtype=torch.uint8)]
        values[0]["session"]["rng"]["torch_cuda"] = copy.deepcopy(archive)
        values[4]["parent_complete_state_sha256"] = engine.tree_hash(values[0])
        values = tuple(values)
        session = self.make(values=values)
        self.assertExact(session.snapshot()["rng"]["torch_cuda"], archive)
        self.update(session)
        saved = session.snapshot()
        self.assertExact(saved["rng"]["torch_cuda"], archive)
        broken = copy.deepcopy(saved)
        broken["rng"]["torch_cuda"][0][0] ^= 1
        with self.assertRaises((ValueError, KeyError, RuntimeError)):
            self.make(values=values).restore(broken)

    def test_missing_or_forged_CUDA_admission_fails_before_CUDA_access(self):
        from unittest.mock import patch
        values=fixture()
        attempted=[]
        def forbidden_cuda_probe(*args,**kwargs):
            attempted.append('cuda_probe')
            raise AssertionError('Unadmitted mode touched CUDA')
        with patch.object(torch.cuda,'is_available',forbidden_cuda_probe), \
             patch.object(torch.cuda,'set_device',forbidden_cuda_probe):
            for kind,limit in (('cuda_engineering',2),('scientific_adaptation',0)):
                with self.subTest(kind=kind),self.assertRaises(ValueError):
                    engine.AdaptationSession(*values,'marginal_tether',engineering_kind=kind,
                        engineering_update_limit=limit,device='cuda:0',admission=None)
            forged={'schema':'supervised_adaptation_admission_v1','kind':'scientific_adaptation',
                'proposal_sha256':engine.PROPOSAL_SHA256,'core_source_sha256':engine.source_bundle_hash(),
                'scope':values[4]['scope'],'arm':'marginal_tether','target_updates':6000,
                'refs':{name:{'path':str(Path(__file__).resolve().parent/'SYNTHETIC_NONEXISTENT_GATE.json'),
                             'sha256':sha('nonexistent signed artifact')}
                        for name in ('freeze','study_contract','root_admission','CPU_gate','CUDA_gate')}}
            with self.assertRaises(ValueError):
                engine.AdaptationSession(*values,'marginal_tether',engineering_kind='scientific_adaptation',
                    engineering_update_limit=0,device='cuda:0',admission=forged)
            altered=copy.deepcopy(forged);altered['target_updates']=5999
            with self.assertRaises(ValueError):
                engine.AdaptationSession(*values,'marginal_tether',engineering_kind='scientific_adaptation',
                    engineering_update_limit=0,device='cuda:0',admission=altered)
        self.assertEqual(attempted,[])
        self.assertFalse(torch.cuda.is_initialized())

    def test_resume_device_and_parent_archive_binding_reject_mutation(self):
        values=fixture()
        session=self.make(values=values)
        saved=session.snapshot()
        broken=copy.deepcopy(saved);broken['device']='cuda:0'
        with self.assertRaises(ValueError):self.make(values=values).restore(broken)
        broken=copy.deepcopy(saved)
        broken['parent_cuda_rng_archive']=[torch.arange(17,dtype=torch.uint8)]
        with self.assertRaises(ValueError):self.make(values=values).restore(broken)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.cuda.is_initialized())

    def test_budget_and_actual_FIT_mode_reject_updates(self):
        values = fixture()
        with self.assertRaises(ValueError):
            self.make(values=values, kind="actual_FIT_zero_update", limit=0)
        session = self.make(values=values, limit=0)
        before = session.snapshot()
        with self.assertRaises(ValueError):
            session.update()
        self.assertExact(session.snapshot(), before)
        session = self.make(values=values, limit=1)
        self.update(session)
        before = session.snapshot()
        with self.assertRaises(ValueError):
            session.update()
        self.assertExact(session.snapshot(), before)


if __name__ == "__main__":
    if not sys.flags.utf8_mode or not sys.flags.dont_write_bytecode:
        raise RuntimeError("Use the authorized UTF8 and no-bytecode CPU interpreter")
    start = time.perf_counter()
    source_before = engine.source_bundle_hash()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AdaptationEngineeringTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    source_after = engine.source_bundle_hash()
    report = {"schema": "independent_CPU_synthetic_adaptation_test_result_v1",
              "status": "passed" if result.wasSuccessful() and source_before == source_after else "failed",
              "tests_run": result.testsRun,
              "failures": [{"test": str(test), "traceback": trace}
                           for test, trace in result.failures],
              "errors": [{"test": str(test), "traceback": trace}
                         for test, trace in result.errors],
              "synthetic_fixture_notes": "Old step6000 schema and nonzero moments were constructed; no6000 parent updates were performed.",
              "synthetic_adaptation_optimizer_updates_executed": AdaptationEngineeringTests.synthetic_updates_executed,
              "synthetic_adaptation_backward_calls_executed": AdaptationEngineeringTests.synthetic_updates_executed,
              "all_engineering_optimizer_steps_observed": AdaptationEngineeringTests.engineering_optimizer_steps,
              "all_engineering_backward_calls_observed": AdaptationEngineeringTests.engineering_backward_calls,
              "numerical_observations": AdaptationEngineeringTests.numerical_observations,
              "scientific_optimizer_updates": 0, "actual_FIT_optimizer_updates": 0,
              "CUDA_initialized": torch.cuda.is_initialized(),
              "source_bundle_sha256_before": source_before,
              "source_bundle_sha256_after": source_after,
              "source_unchanged_during_tests": source_before == source_after,
              "test_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "python_executable": sys.executable, "torch_version": str(torch.__version__),
              "elapsed_seconds": time.perf_counter()-start}
    sequence = 1
    while True:
        report_path = Path(__file__).with_name("CPU_SYNTHETIC_TEST_RESULT_v%d.json" % sequence)
        if not report_path.exists():
            break
        sequence += 1
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("RESULT_JSON=" + str(report_path))
    print("SYNTHETIC_ENGINEERING_ADAPTATION_UPDATES=" +
          str(AdaptationEngineeringTests.synthetic_updates_executed))
    print("SCIENTIFIC_UPDATES=0; ACTUAL_FIT_UPDATES=0; CUDA_INITIALIZED=" +
          str(torch.cuda.is_initialized()))
    raise SystemExit(0 if report["status"] == "passed" else 1)
