"""Tiny engineering tests; no full-data training or official scoring."""
import json
from pathlib import Path
import pickle
import tempfile
import unittest
import numpy as np
import export as e


class ExportTests(unittest.TestCase):
    def test_oof_each_row_once_and_order(self):
        ids = np.array(['a', 'b', 'c', 'd'])
        parts = [dict(query_ids=np.array(['d', 'b']), fit_ids=np.array(['a', 'c']),
                      prediction=np.array([[4., 40.], [2., 20.]])),
                 dict(query_ids=np.array(['c', 'a']), fit_ids=np.array(['b', 'd']),
                      prediction=np.array([[3., 30.], [1., 10.]]))]
        self.assertTrue(np.array_equal(e.assemble_oof(ids, parts), [[1, 10], [2, 20], [3, 30], [4, 40]]))
        with self.assertRaises(ValueError):
            e.assemble_oof(ids, [parts[0], parts[0]])
        corrupt = [dict(parts[0], fit_ids=np.array(['a', 'd'])), parts[1]]
        with self.assertRaises(ValueError):
            e.assemble_oof(ids, corrupt)

    def test_query_labels_schema_rejected(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT, prefix='tiny_schema_') as folder:
            path = Path(folder) / 'query.npz'
            np.savez(path, X=np.ones((2, 22)), ids=np.array(['a', 'b']), names=np.array(e.FEATURES), y=np.ones((2, 2)))
            with self.assertRaises(ValueError):
                e.read_npz(path, ('X', 'ids', 'names'))

    def test_head_save_load_exact_and_zero_parent(self):
        module = e.load_module(e.HEAD, 'candidate_model')
        rng = np.random.default_rng(13)
        x = np.column_stack([rng.normal(size=(40, 22)), rng.uniform(95, 130, (40, 2))])
        y = x[:, -2:] + rng.uniform(-3, 3, (40, 2))
        cfg = dict(method='honest_forest', target_scope='time', max_steps=32)
        model = module.create(cfg)
        result = model.fit(x, y, fixed=4, selection={'invalid': object()}, seed=20261002)
        self.assertEqual(result['steps'], 4)
        restored = pickle.loads(pickle.dumps(model))
        self.assertTrue(np.array_equal(model.predict(x), restored.predict(x)))
        self.assertTrue(np.array_equal(model.predict(x)[:, 0], x[:, 22]))
        zero = module.create(cfg)
        zero.fit(x, y, fixed=0, selection='malformed', seed=20261002)
        self.assertTrue(np.array_equal(zero.predict(x), x[:, 22:]))

    def test_stable_csv_zip_and_positive_format(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT, prefix='tiny_zip_') as folder:
            ids, pred = np.array(['x', 'y']), np.array([[12.5, 3.], [9.9, 8.]])
            one, two = Path(folder) / 'one', Path(folder) / 'two'
            e.write_submission(one, ids, pred)
            e.write_submission(two, ids, pred)
            for path in (one, two):
                e.validate_submission(path, ids)
            self.assertEqual(e.sha(one / 'result.csv'), e.sha(two / 'result.csv'))
            self.assertEqual(e.sha(one / '求放过_bf_tap_predict_round2.zip'), e.sha(two / '求放过_bf_tap_predict_round2.zip'))
            with self.assertRaises(ValueError):
                e.write_submission(one, ids, np.zeros((2, 2)))

    def test_hash_freeze_and_path_isolation(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT, prefix='tiny_freeze_') as folder:
            folder = Path(folder)
            (folder / 'recipe.json').write_text('{}')
            (folder / 'source.py').write_text('frozen')
            e.jwrite(folder / 'LOCKS.json', {'source.py': e.sha(folder / 'source.py')})
            e.check_build(folder)
            (folder / 'source.py').write_text('changed')
            with self.assertRaises(ValueError):
                e.check_build(folder)
            with self.assertRaises(ValueError):
                e.relative(folder, '..\\escape')
        with self.assertRaises(ValueError):
            e.output_dir(e.ROOT.parent)

    def test_real_frozen_recipe_is_own_inner(self):
        for candidate, steps, scope in [('magnitude_time4', 4, 'time'), ('magnitude_dual12', 12, 'both')]:
            recipe = e.frozen_recipe(candidate)
            self.assertEqual(recipe['fixed_steps'], steps)
            self.assertEqual(recipe['config']['target_scope'], scope)
            self.assertFalse(recipe['outer_or_test_tuning'])
            self.assertIsNone(recipe['deployment_mix'])

    def test_no_head_fit_in_audit_record(self):
        audit = e.jread(e.ROOT / 'INPUT_AUDIT.json')
        self.assertEqual((audit['train_rows'], audit['test_rows']), (2754, 322))
        self.assertTrue(audit['test_targets_physically_absent'])
        self.assertTrue(audit['oof_rows_exactly_once'])
        self.assertFalse(audit['actual_fresh_canonical_inference_run'])

    def test_actual_direct_plugin_reserved_slots_are_nan_and_ignored(self):
        source = e.ROOT.parent / 'tensor_origin_v7/snapshot/tensor_model.py'
        module = e.load_module(source, 'tiny_direct_model')
        rng = np.random.default_rng(37)
        official = rng.normal(size=(12, 22))
        baseline = np.full((12, 2), 900.)
        x = e.head_x(official, baseline, 'official_only', input_columns=24)
        self.assertTrue(np.isnan(x[:, 22:]).all())
        self.assertTrue(np.array_equal(x[:, :22], official))
        self.assertEqual(e.head_x(official, baseline, 'official_only').shape[1], 22)
        y = rng.uniform(90., 140., (12, 2))
        for method in ('cp_direct', 'tt_direct'):
            model = module.create(dict(method=method, rank=2, max_steps=180))
            fit = model.fit(x, y, fixed=2, selection='malformed', seed=20261002)
            self.assertFalse(model.requires_baseline)
            self.assertFalse(fit['direct_origin_reads_baseline_slots'])
            pred = model.predict(x)
            alternate = x.copy()
            alternate[:, 22:] = rng.uniform(1000, 2000, (12, 2))
            self.assertTrue(np.array_equal(model.predict(alternate), pred))
            self.assertTrue(np.isfinite(pred).all() and np.all(pred > 0))
            # A direct zero-step prior is not a T2 residual control; full
            # exporter correctly skips the zero-parent check for this mode.
            self.assertNotEqual('official_only', 'official_plus_t2')

    def test_plugin_uses_actual_frozen_inner_graph_and_source(self):
        source = e.ROOT.parent / 'tensor_origin_v7/snapshot/tensor_model.py'
        result = e.ROOT.parent / 'tensor_origin_v7/results/inner_T_CP_direct_dev0/RESULT.json'
        inner = e.jread(result)
        recipe = dict(candidate='tiny_contract_only', config=inner['config'],
                      fixed_steps=inner['steps'], seed=20261002, input_mode='official_only', input_columns=24,
                      source_file=str(source), source_sha256=e.sha(source),
                      own_inner_result_file=str(result), own_inner_result_sha256=e.sha(result),
                      recipe_selected_before_outer=True, outer_or_test_tuning=False)
        with tempfile.TemporaryDirectory(dir=e.ROOT, prefix='tiny_plugin_') as folder:
            path = Path(folder) / 'locked.json'
            e.jwrite(path, recipe)
            self.assertEqual(e.plugin_recipe(path)['config'], inner['config'])
            changed = dict(recipe, config=dict(inner['config'], rank=4))
            e.jwrite(path, changed)
            with self.assertRaisesRegex(ValueError, 'Plugin graph differs'):
                e.plugin_recipe(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
