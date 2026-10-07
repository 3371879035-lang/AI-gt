"""Pure toy checks for a fixed-geometry, V11-equivalent response solver.

No official FIT, query truth, trained geometry, or production packet is loaded.
These checks establish equations and engineering contracts only. They do not
establish scientific benefit, end-to-end honesty, or readiness for a real run.
Run only after the response implementation's interface has been confirmed.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import importlib.util
from pathlib import Path
import pickle
import tempfile
import sys
import unittest

import numpy as np
import torch

from response import FrozenGeometryResponse, load_original_kernel


ORIGINAL_KERNEL_SHA256 = "1eeb8f7d7d6b6eaa179af0ca5321238c22f70c4428194f109d8534777d0b2e35"
RIDGE = 0.1
ATOL = 1e-11


def toy_world(n=20, nq=6):
    """Private-generator synthetic features; IDs are arbitrary toy integers."""
    generator = torch.Generator(device="cpu").manual_seed(17611)
    keys = torch.randn(n, 64, generator=generator, dtype=torch.float32) * 0.25
    query = torch.randn(nq, 64, generator=generator, dtype=torch.float32) * 0.25
    values = (40.0 + 3.0 * keys[:, :1] +
              torch.arange(n, dtype=torch.float32)[:, None] * 0.125)
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    query_ids = np.arange(3000, 3000 + nq, dtype=np.int64)
    return keys, values, ids, query, query_ids


def allowed_except(ids, query_ids):
    """The entire toy FIT query chunk is excluded for every query row."""
    keep = ~np.isin(ids, query_ids)
    return torch.tensor(np.broadcast_to(keep, (len(query_ids), len(ids))).copy(),
                        dtype=torch.bool)


def direct_v11_normal_equation(kernel, keys, values, query, mask=None):
    """Independent uncentered 65-column normal equation, intercept unpenalized."""
    _, weights = kernel.literal_kernel(query, keys, values, T=2.0, mask=mask)
    penalty = torch.diag(torch.tensor([0.0] + [RIDGE] * 64,
                                     dtype=torch.float64))
    predictions = []
    for row, a in enumerate(weights):
        d = torch.cat((torch.ones(len(keys), 1, dtype=torch.float64),
                       keys.double() - query[row].double()), dim=1)
        system = d.T @ (a[:, None] * d) + penalty
        rhs = d.T @ (a[:, None] * values.double())
        coefficient = torch.linalg.solve(system, rhs)
        predictions.append(coefficient[0])
    return torch.stack(predictions), weights


def write_toy_packet(path, packet, body=None):
    """Manipulate only this test's own temporary pickle and toy tensor payload."""
    if body is not None:
        packet["body"] = pickle.dumps(body, protocol=5)
        packet["body_sha256"] = hashlib.sha256(packet["body"]).hexdigest()
    path.write_bytes(pickle.dumps(packet, protocol=5))


class ResponseToyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = load_original_kernel()

    def assert_close(self, actual, expected, atol=ATOL):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=atol)

    def test_original_source_binding(self):
        source = Path(inspect.getsourcefile(self.kernel.literal_kernel)).resolve()
        self.assertEqual(source.name, "model.py")
        self.assertEqual(source.parent.name, "snapshot")
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         ORIGINAL_KERNEL_SHA256)

    def test_relocated_snapshot_has_exact_self_contained_kernel(self):
        original_source = Path(inspect.getsourcefile(self.kernel.literal_kernel)).resolve()
        response_source = Path(inspect.getsourcefile(FrozenGeometryResponse)).resolve()
        keys, values, ids, query, query_ids = toy_world(n=8, nq=2)
        before_torch = torch.get_rng_state().clone()
        before_numpy = copy.deepcopy(np.random.get_state())
        with tempfile.TemporaryDirectory(prefix="response_relocation_toy_") as directory:
            snapshot = Path(directory)/"snapshot"
            snapshot.mkdir()
            relocated_response = snapshot/"response.py"
            relocated_response.write_bytes(response_source.read_bytes())
            local_model = snapshot/"model.py"
            local_model.write_bytes(original_source.read_bytes())
            module_name = "_response_relocation_toy_module"
            spec = importlib.util.spec_from_file_location(module_name, relocated_response)
            relocated = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = relocated
            try:
                spec.loader.exec_module(relocated)
                self.assertEqual(relocated.ORIGINAL_SOURCE.resolve(), local_model.resolve())
                local_kernel = relocated.load_original_kernel()
                self.assertEqual(Path(inspect.getsourcefile(local_kernel.literal_kernel)).resolve(),
                                 local_model.resolve())
                self.assertEqual(hashlib.sha256(local_model.read_bytes()).hexdigest(),
                                 ORIGINAL_KERNEL_SHA256)
                response = relocated.FrozenGeometryResponse(keys, values, ids)
                actual, _ = response.predict_heldout(query, query_ids, mode="constant")
                expected, _ = self.kernel.literal_kernel(query, keys, values, T=2.)
                self.assertTrue(torch.equal(actual, expected))
                local_model.write_bytes(local_model.read_bytes()+b"\n# toy tamper\n")
                with self.assertRaises(ValueError):
                    relocated.load_original_kernel()
            finally:
                sys.modules.pop(module_name, None)
        self.assertTrue(torch.equal(torch.get_rng_state(), before_torch))
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], before_numpy[0])
        np.testing.assert_array_equal(after_numpy[1], before_numpy[1])
        self.assertEqual(after_numpy[2:], before_numpy[2:])

    def test_constant_is_original_byteexact(self):
        keys, values, ids, query, query_ids = toy_world(n=8)
        response = FrozenGeometryResponse(keys, values, ids)
        expected, _ = self.kernel.literal_kernel(query, keys, values, T=2.0)
        actual, diagnostics = response.predict_heldout(query, query_ids, mode="constant")
        self.assertEqual(actual.dtype, torch.float64)
        self.assertEqual(tuple(actual.shape), (len(query), 1))
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.numpy().tobytes(), expected.numpy().tobytes())
        self.assertIsInstance(diagnostics, dict)

    def test_centered_cholesky_matches_v11_equation_and_equivalent_weights(self):
        keys, values, ids, query, query_ids = toy_world()
        response = FrozenGeometryResponse(keys, values, ids)
        expected, _ = direct_v11_normal_equation(self.kernel, keys, values, query)
        actual, diagnostics = response.predict_heldout(query, query_ids, mode="local_linear")
        self.assert_close(actual, expected)
        equivalent = response.equivalent_weights(query)
        self.assertIsInstance(equivalent, np.ndarray)
        self.assertEqual(equivalent.dtype, np.dtype(np.float64))
        self.assertEqual(equivalent.shape, (len(query), len(keys)))
        np.testing.assert_allclose(equivalent.sum(axis=1), 1.0, rtol=0.0, atol=ATOL)
        self.assert_close(torch.from_numpy(equivalent @ values.double().numpy()), actual)
        self.assertIsInstance(diagnostics, dict)
        # Equivalent local-linear weights may be signed. Nonnegativity is not
        # asserted: it would incorrectly impose the constant model's contract.

    def test_zero_slope_and_common_label_shift(self):
        keys, values, ids, query, query_ids = toy_world()
        constant_values = torch.full_like(values, 7.25)
        response = FrozenGeometryResponse(keys, constant_values, ids)
        constant, _ = response.predict_heldout(query, query_ids, mode="constant")
        local, _ = response.predict_heldout(query, query_ids, mode="local_linear")
        self.assert_close(local, constant)
        self.assert_close(local, torch.full_like(local, 7.25))
        # Binary-fraction values and a binary-fraction shift make the float32
        # input change exact, so input quantization cannot masquerade as error.
        shift_values = 8.0 + torch.arange(len(keys), dtype=torch.float32)[:, None] * 0.125
        original = FrozenGeometryResponse(keys, shift_values, ids)
        shifted = FrozenGeometryResponse(keys, shift_values + 0.5, ids)
        for mode in ("constant", "local_linear"):
            first, _ = original.predict_heldout(query, query_ids, mode=mode)
            second, _ = shifted.predict_heldout(query, query_ids, mode=mode)
            self.assert_close(second, first + 0.5)

    def test_duplicate_keys_mass_and_unique_ridge_solution(self):
        keys = torch.zeros(8, 64, dtype=torch.float32)
        keys[:, 0] = 0.75
        values = torch.arange(8, dtype=torch.float32)[:, None] + 10.0
        ids = np.arange(8, dtype=np.int64)
        query = torch.zeros(2, 64, dtype=torch.float32)
        query[:, 0] = torch.tensor([-0.5, 1.25])
        query_ids = np.array([100, 101], dtype=np.int64)
        response = FrozenGeometryResponse(keys, values, ids)
        expected, weights = self.kernel.literal_kernel(query, keys, values, T=2.0)
        self.assert_close(weights, torch.full_like(weights, 1.0 / 8.0))
        local, _ = response.predict_heldout(query, query_ids, mode="local_linear")
        self.assert_close(local, expected)
        self.assertTrue(bool(torch.isfinite(local).all()))
        # Replicating each support row preserves normalized moments and lambda;
        # distinct toy IDs are required even when all key content is identical.
        doubled = FrozenGeometryResponse(keys.repeat_interleave(2, 0),
                                         values.repeat_interleave(2, 0),
                                         np.arange(200, 216, dtype=np.int64))
        doubled_local, _ = doubled.predict_heldout(query, query_ids, mode="local_linear")
        self.assert_close(doubled_local, local)
        with self.assertRaises((ValueError, RuntimeError, TypeError)):
            FrozenGeometryResponse(keys, values, np.zeros(8, dtype=np.int64))

    def test_explicit_affine_ridge_shrink_equation(self):
        coordinates = torch.tensor([-3., -2., -1., 0., 0., 1., 2., 3.],
                                   dtype=torch.float32)
        keys = torch.zeros(8, 64, dtype=torch.float32)
        keys[:, 0] = coordinates
        values = (11.0 + 2.0 * coordinates)[:, None]
        query = torch.zeros(2, 64, dtype=torch.float32)
        query[:, 0] = torch.tensor([0.5, 1.25])
        response = FrozenGeometryResponse(keys, values, np.arange(8, dtype=np.int64))
        actual, _ = response.predict_heldout(query, np.array([200, 201]), mode="local_linear")
        _, weights = self.kernel.literal_kernel(query, keys, values, T=2.0)
        z = coordinates.double()
        mean = (weights * z[None]).sum(1)
        variance = (weights * (z[None] - mean[:, None]).square()).sum(1)
        slope = 2.0 * variance / (variance + RIDGE)
        expected = (11.0 + 2.0 * mean - (mean - query[:, 0].double()) * slope)[:, None]
        self.assert_close(actual, expected)
        self.assertTrue(bool((slope > 0).all() and (slope < 2.0).all()))

    def test_entire_fit_query_chunk_excluded(self):
        keys, values, ids, _, _ = toy_world()
        selected = np.array([1, 4, 7])
        query, query_ids = keys[selected].clone(), ids[selected].copy()
        mask = allowed_except(ids, query_ids)
        response = FrozenGeometryResponse(keys, values, ids)
        expected, weights = self.kernel.literal_kernel(query, keys, values, T=2.0, mask=mask)
        actual, _ = response.predict_fit_chunk(query, query_ids, mode="constant")
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(bool((weights[:, selected] == 0).all()))
        expected_local, _ = direct_v11_normal_equation(self.kernel, keys, values, query, mask)
        actual_local, _ = response.predict_fit_chunk(query, query_ids, mode="local_linear")
        self.assert_close(actual_local, expected_local)
        equivalent = response.equivalent_weights(query, mask=mask)
        np.testing.assert_array_equal(equivalent[:, selected], 0.0)
        self.assert_close(torch.from_numpy(equivalent @ values.double().numpy()), actual_local)
        # Splitting this FIT chunk would change the excluded support world;
        # heldout grouping invariance must not be misapplied to FIT chunks.

    def test_role_and_shape_fail_closed(self):
        keys, values, ids, query, query_ids = toy_world(n=8, nq=2)
        response = FrozenGeometryResponse(keys, values, ids)
        for mode in ("constant", "local_linear"):
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                response.predict_heldout(query, np.array([ids[0], query_ids[1]]), mode=mode)
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                response.predict_heldout(query, np.array([query_ids[0], query_ids[0]]), mode=mode)
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                response.predict_fit_chunk(query[:1], query_ids[:1], mode=mode)
            wrong_key = keys[:1].clone()
            wrong_key[0, 0] += 0.125
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                response.predict_fit_chunk(wrong_key, ids[:1], mode=mode)
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                response.predict_fit_chunk(keys, ids, mode=mode)
        with self.assertRaises((ValueError, RuntimeError, TypeError)):
            response.predict_heldout(query, query_ids, mode="new_estimator")
        for bad_keys, bad_values in ((keys[:, :63], values), (keys, values[:, 0]),
                                     (keys.double(), values)):
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                FrozenGeometryResponse(bad_keys, bad_values, ids)
        bad_values = values.clone()
        bad_values[0, 0] = float("nan")
        with self.assertRaises((ValueError, RuntimeError, TypeError)):
            FrozenGeometryResponse(keys, bad_values, ids)
        with self.assertRaises((ValueError, RuntimeError, TypeError)):
            FrozenGeometryResponse(keys, values, ids, binding={"query_labels": "forbidden toy field"})

    def test_fit_key_must_match_frozen_bytes_including_signed_zero(self):
        keys, values, ids, _, _ = toy_world(n=8)
        keys[0, 63] = 0.0
        response = FrozenGeometryResponse(keys, values, ids)
        changed = keys[:1].clone()
        changed[0, 63] = -0.0
        self.assertTrue(torch.equal(changed, keys[:1]))
        self.assertNotEqual(changed.numpy().tobytes(), keys[:1].numpy().tobytes())
        for mode in ("constant", "local_linear"):
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                response.predict_fit_chunk(changed, ids[:1], mode=mode)

    def test_heldout_grouping_invariance(self):
        keys, values, ids, query, query_ids = toy_world()
        response = FrozenGeometryResponse(keys, values, ids)
        for mode in ("constant", "local_linear"):
            together, _ = response.predict_heldout(query, query_ids, mode=mode)
            separately = torch.cat([response.predict_heldout(query[i:i+1],
                                      query_ids[i:i+1], mode=mode)[0]
                                    for i in range(len(query))])
            chunks = torch.cat([response.predict_heldout(query[i:i+2],
                                 query_ids[i:i+2], mode=mode)[0]
                                for i in range(0, len(query), 2)])
            if mode == "constant":
                self.assertTrue(torch.equal(together, separately))
                self.assertTrue(torch.equal(together, chunks))
            else:
                self.assert_close(together, separately)
                self.assert_close(together, chunks)

    def test_save_load_exact(self):
        keys, values, ids, query, query_ids = toy_world()
        response = FrozenGeometryResponse(keys, values, ids,
                                          binding={"fold": -1, "target_space": "raw_time"})
        with tempfile.TemporaryDirectory(prefix="frozen_response_toy_") as directory:
            path = Path(directory) / "toy_response.pt"
            response.save(path)
            loaded = FrozenGeometryResponse.load(path)
            for mode in ("constant", "local_linear"):
                before, _ = response.predict_heldout(query, query_ids, mode=mode)
                after, _ = loaded.predict_heldout(query, query_ids, mode=mode)
                self.assertTrue(torch.equal(before, after))
            np.testing.assert_array_equal(response.equivalent_weights(query),
                                          loaded.equivalent_weights(query))

    def test_archive_schema_source_digest_and_content_tampering_rejected(self):
        keys, values, ids, _, _ = toy_world(n=8)
        response = FrozenGeometryResponse(keys, values, ids,
                                          binding={"fold": -1, "target_space": "raw_time"})
        with tempfile.TemporaryDirectory(prefix="frozen_response_tamper_toy_") as directory:
            path = Path(directory) / "toy_response.pt"
            response.save(path)
            packet = pickle.loads(path.read_bytes())
            self.assertEqual(set(packet), {"schema", "original_source_sha256", "body_sha256", "body"})
            self.assertEqual(packet["original_source_sha256"], ORIGINAL_KERNEL_SHA256)
            body = pickle.loads(packet["body"])
            self.assertEqual(set(body), {"keys", "values", "ids", "binding", "memory_digest"})
            for label in ("schema", "source", "body_hash", "memory_digest", "values",
                          "extra_outer_field", "extra_memory_field"):
                with self.subTest(field=label):
                    modified = copy.deepcopy(packet)
                    changed_body = None
                    if label == "schema":
                        modified["schema"] = "TOY_TAMPER_REJECT"
                    elif label == "source":
                        modified["original_source_sha256"] = "0" * 64
                    elif label == "body_hash":
                        modified["body_sha256"] = "0" * 64
                    elif label == "extra_outer_field":
                        modified["query_truth"] = "synthetic forbidden field"
                    else:
                        changed_body = copy.deepcopy(body)
                        if label == "memory_digest":
                            changed_body["memory_digest"] = "0" * 64
                        elif label == "values":
                            changed_body["values"][0, 0] += 1.0
                        elif label == "extra_memory_field":
                            changed_body["query_truth"] = "synthetic forbidden field"
                    corrupt = Path(directory) / ("tampered_" + label + ".pt")
                    write_toy_packet(corrupt, modified, changed_body)
                    with self.assertRaises((ValueError, RuntimeError, TypeError, KeyError)):
                        FrozenGeometryResponse.load(corrupt)

    def test_input_clones_and_rng_are_not_mutated(self):
        keys, values, ids, query, query_ids = toy_world()
        baseline_inputs = (keys.clone(), values.clone(), ids.copy(), query.clone(), query_ids.copy())
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = copy.deepcopy(np.random.get_state())
        response = FrozenGeometryResponse(keys, values, ids,
                                          binding={"fold": -1, "target_space": "raw_time"})
        baseline, _ = response.predict_heldout(query, query_ids, mode="local_linear")
        for mode in ("constant", "local_linear"):
            response.predict_heldout(query, query_ids, mode=mode)
            response.predict_fit_chunk(keys[:2], ids[:2], mode=mode)
        equivalent = response.equivalent_weights(query)
        equivalent[:] = 0.0
        with tempfile.TemporaryDirectory(prefix="frozen_response_immutable_toy_") as directory:
            path = Path(directory) / "toy_response.pt"
            response.save(path)
            FrozenGeometryResponse.load(path).predict_heldout(query, query_ids, mode="local_linear")
        for actual, expected in zip((keys, values, ids, query, query_ids), baseline_inputs):
            if torch.is_tensor(actual):
                self.assertTrue(torch.equal(actual, expected))
            else:
                np.testing.assert_array_equal(actual, expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], numpy_rng[0])
        np.testing.assert_array_equal(after_numpy[1], numpy_rng[1])
        self.assertEqual(after_numpy[2:], numpy_rng[2:])
        # Caller-owned memory may be changed later; immutable internal clones
        # must retain the exact frozen toy response and original ID membership.
        keys[:] = 0.0
        values[:] = -500.0
        ids[:] = -999
        after, _ = response.predict_heldout(query, query_ids, mode="local_linear")
        self.assertTrue(torch.equal(after, baseline))

    def test_internal_memory_mutation_is_detected(self):
        keys, values, ids, query, query_ids = toy_world(n=8)
        for field in ("keys", "values", "ids", "binding"):
            with self.subTest(field=field):
                response = FrozenGeometryResponse(keys, values, ids,
                                                  binding={"fold": -1, "target_space": "raw_time"})
                if field == "keys":
                    response.support_keys[0, 0] += 1.0
                elif field == "values":
                    response.support_values[0, 0] += 1.0
                elif field == "ids":
                    response.support_ids[0] += 1000
                else:
                    response.binding["fold"] = -2
                with self.assertRaises((ValueError, RuntimeError, TypeError)):
                    response.predict_heldout(query, query_ids, mode="constant")
                with tempfile.TemporaryDirectory(prefix="frozen_response_mutated_toy_") as directory:
                    with self.assertRaises((ValueError, RuntimeError, TypeError)):
                        response.save(Path(directory) / "toy_response.pt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
