import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy
import unittest
import numpy as np
import baseline_protocol as protocol
from nested_w07_worker import validate_trace


class NestedParentBoundaries(unittest.TestCase):
    def test_all_paths_are_isolated_and_source_only(self):
        root = Path(__file__).resolve().parents[1]
        for path in (protocol.OLD, protocol.DATA, protocol.CACHE, protocol.FIVE):
            self.assertTrue(path.resolve().is_relative_to(root))
        contract = protocol.source_contract('w07b')
        self.assertFalse(contract['w07_recipe']['full_training_calibration_reused'])
        self.assertEqual(len(contract['w07_recipe']['members']), 19)

    def test_nested_predictor_never_receives_query_in_fit(self):
        parent = {'rows': 24, 'selection_fraction': .2, 'selection_seed': 4,
                  'parent_oof_splits': 3, 'parent_oof_seed': 7}
        tr, va = np.arange(18), np.arange(18, 24)
        calls = []
        def fake(fit, query):
            self.assertFalse(np.intersect1d(fit, query).size)
            self.assertFalse(np.intersect1d(fit, va).size)
            calls.append((fit.copy(), query.copy()))
            return np.tile([500., 120.], (len(query), 1)), {'fit_labels_only': True}
        arrays, trace = protocol.nested_bundle(tr, va, parent, fake)
        self.assertEqual(len(calls), 8)
        a = set(arrays['selection_train_idx'])
        for row in trace:
            if row['stage'].startswith('selection'): self.assertTrue(set(row['fit_idx']) <= a)

    def test_query_in_calibration_is_rejected(self):
        arrays = {'train_idx': np.array([0, 1, 2]), 'valid_idx': np.array([3]),
                  'selection_train_idx': np.array([0, 1]), 'selection_valid_idx': np.array([2])}
        detail = {'calibration_fit_idx': [0, 1], 'full_data_calibration_used': False,
                  'calibration_trace': [{'fit_idx': [0], 'eval_idx': [1]}],
                  'outer_fit': {'member_count': 19, 'members': [{'fit_idx': [0, 1], 'evaluation_labels_used': False}]}}
        meta = {'fit_trace': [{'stage': 'selection_valid', 'fit_idx': [0, 1], 'eval_idx': [2], 'detail': detail}]}
        self.assertTrue(validate_trace(meta, arrays)['selection_query_excluded'])
        bad = copy.deepcopy(meta); bad['fit_trace'][0]['detail']['calibration_trace'][0]['fit_idx'] = [0, 2]
        with self.assertRaises(ValueError): validate_trace(bad, arrays)


if __name__ == '__main__': unittest.main()
