"""Synthetic capsule role checks only. No canonical build or fitting is executed."""
from pathlib import Path
import copy
import unittest

import numpy as np

import canonical_capsule as adapter


class BlindCapsuleRoles(unittest.TestCase):
    def setUp(self):
        self.protocol = {"rows": 11, "feature_names": ["a", "b"], "dataset_sha256": "synthetic-role-only"}
        self.capsule = {"fit_x": np.arange(6, dtype=float).reshape(3, 2),
                        "fit_y": np.ones((3, 2)), "fit_ids": np.array(["f0", "f1", "f2"]),
                        "fit_idx": np.array([7, 1, 9]), "query_x": np.array([[31., 32.], [41., 42.]]),
                        "query_ids": np.array(["q0", "q1"]), "query_idx": np.array([8, 2]),
                        "names": np.array(["a", "b"])}

    def safe(self, capsule=None, protocol=None):
        return adapter.safe_dataset(self.capsule if capsule is None else capsule,
                                    self.protocol if protocol is None else protocol, "synthetic-role-only")

    def test_noncontiguous_positions_and_target_sentinels(self):
        dataset, fit, query = self.safe()
        x, y, ids, names, protocol = dataset
        np.testing.assert_array_equal(x[fit], self.capsule["fit_x"])
        np.testing.assert_array_equal(x[query], self.capsule["query_x"])
        np.testing.assert_array_equal(y[fit], self.capsule["fit_y"])
        np.testing.assert_array_equal(ids[fit], self.capsule["fit_ids"])
        np.testing.assert_array_equal(ids[query], self.capsule["query_ids"])
        excluded = np.ones(self.protocol["rows"], dtype=bool); excluded[fit] = False
        self.assertTrue(np.isnan(y[excluded]).all())
        excluded[query] = False
        self.assertTrue(np.isnan(x[excluded]).all())
        self.assertTrue(np.all(ids[excluded] == ""))
        np.testing.assert_array_equal(names, self.capsule["names"])
        self.assertEqual(protocol, self.protocol)

    def test_query_labels_physically_rejected(self):
        for key in ("query_y", "selection_y", "outer_y", "X", "y"):
            capsule = dict(self.capsule, **{key: np.zeros((2, 2))})
            with self.subTest(field=key), self.assertRaises(ValueError): self.safe(capsule)

    def test_index_overlap_duplicates_and_nonintegers_rejected(self):
        for key,value in (("query_idx", np.array([7,2])), ("fit_idx", np.array([7,7,9])),
                          ("query_idx", np.array([8.,2.])), ("query_idx", np.array([8,11]))):
            with self.subTest(field=key), self.assertRaises(ValueError):self.safe(dict(self.capsule, **{key:value}))

    def test_id_overlap_rejected(self):
        with self.assertRaises(ValueError):self.safe(dict(self.capsule, query_ids=np.array(["f0","q1"])))

    def test_nonfinite_inputs_and_nonpositive_fit_targets_rejected(self):
        for key in ("fit_x", "fit_y", "query_x"):
            capsule=copy.deepcopy(self.capsule);capsule[key][0,0]=np.nan
            with self.subTest(field=key), self.assertRaises(ValueError):self.safe(capsule)
        capsule=copy.deepcopy(self.capsule);capsule["fit_y"][0,0]=0
        with self.assertRaises(ValueError):self.safe(capsule)

    def test_feature_order_and_dataset_identity_rejected(self):
        with self.assertRaises(ValueError):self.safe(dict(self.capsule, names=np.array(["b","a"])))
        with self.assertRaises(ValueError):self.safe(protocol=dict(self.protocol,dataset_sha256="wrong"))

    def test_no_input_mutation_or_fitted_state_created(self):
        before=copy.deepcopy(self.capsule)
        self.safe()
        for key in before:np.testing.assert_array_equal(before[key],self.capsule[key])
        self.assertNotIn("_composed_blind_canonical_parent", __import__("sys").modules)

    def test_original_engine_target_access_is_fit_only(self):
        original=Path(r"D:\AI+钢铁\research\overnight_20260930\canonical_parent.py")
        audit=adapter.audit_build_parent_source(original)
        self.assertTrue(audit["all_target_accesses_are_y_tr"])
        self.assertEqual(audit["target_access_count"],5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
