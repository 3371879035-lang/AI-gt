import copy
import unittest
from boundaries import BoundaryError, stage_boundary, matched_comparison, service_graph, classify_result, submission_identity


class BoundaryContracts(unittest.TestCase):
    def stage(self):
        return {'fit_ids': [0, 1, 2, 3], 'query_ids': [4, 5],
                'normalizer_fit_ids': [0, 1, 2, 3], 'worker_target_ids': [0, 1, 2, 3],
                'teacher_nodes': {'foldA': {'fit_label_ids': [2, 3]}},
                'teacher_uses': [{'teacher': 'foldA', 'output_ids': [0, 1], 'row_excluded': True}]}

    def test_legal_current_fit_oof(self):
        self.assertEqual(stage_boundary(self.stage())['teacher_count'], 1)

    def test_global_oof_repartition_indirect_leak(self):
        s = self.stage()
        s['teacher_nodes']['foldA']['fit_label_ids'] = [2, 3, 4]
        with self.assertRaisesRegex(BoundaryError, 'outside current FIT'):
            stage_boundary(s)

    def test_nested_teacher_calibration_leak(self):
        s = self.stage()
        s['teacher_nodes']['foldA']['ancestors'] = ['calibrator']
        s['teacher_nodes']['calibrator'] = {'calibration_label_ids': [4]}
        with self.assertRaises(BoundaryError): stage_boundary(s)

    def test_teacher_self_exclusion_false(self):
        s = self.stage(); s['teacher_nodes']['foldA']['fit_label_ids'] = [0, 2]
        with self.assertRaisesRegex(BoundaryError, 'row exclusion'): stage_boundary(s)

    def test_capsule_contains_query_truth(self):
        s = self.stage(); s['worker_target_ids'].append(4)
        with self.assertRaisesRegex(BoundaryError, 'physically'): stage_boundary(s)

    def test_query_x_not_normalizer_fit(self):
        s = self.stage(); s['normalizer_fit_ids'].append(4)
        with self.assertRaises(BoundaryError): stage_boundary(s)

    def test_teacher_cycles_fail_closed(self):
        s = self.stage(); s['teacher_nodes']['foldA']['ancestors'] = ['foldA']
        with self.assertRaisesRegex(BoundaryError, 'cycle'): stage_boundary(s)

    def metadata(self):
        return dict(data_hash='d', fit_hash='f', query_hash='q', fold='dev0',
                    units={'Iron': 'ton', 'Time': 'minute'}, metric='MAE',
                    parent_recipe_hash='w07', parent_stage_hash='a')

    def test_more_689_rows_cannot_be_structure_gain(self):
        a = self.metadata(); b = copy.deepcopy(a); b['fit_hash'] = 'more689'
        with self.assertRaisesRegex(BoundaryError, 'fit_hash'): matched_comparison(a, b)

    def test_reconstructed_t2_vs_e235_rejected(self):
        a = self.metadata(); b = copy.deepcopy(a); b['parent_recipe_hash'] = 'e235'
        with self.assertRaises(BoundaryError): matched_comparison(a, b)

    def test_units_and_metric_are_not_interchangeable(self):
        a = self.metadata(); b = copy.deepcopy(a); b['units']['Time'] = 'second'
        with self.assertRaises(BoundaryError): matched_comparison(a, b)
        b = copy.deepcopy(a); b['metric'] = 'WMAPE'
        with self.assertRaises(BoundaryError): matched_comparison(a, b)

    def graph(self):
        return dict(source_graph_hash='graph', member_roles=['role141'], decoder='exp',
                    calibration_recipe='fit-only', input_fields=['x'],
                    trained_targets=['Time'], units={'Iron': 'ton', 'Time': 'minute'})

    def test_421_local_vs_141_deployed_rejected(self):
        a = self.graph(); b = copy.deepcopy(a); a['member_roles'] = ['role421']
        with self.assertRaisesRegex(BoundaryError, 'member_roles'): service_graph(a, b)

    def test_query_block_shift_is_real_graph_change(self):
        a = self.graph(); b = copy.deepcopy(a); b['query_block_alignment'] = True
        with self.assertRaises(BoundaryError): service_graph(a, b)

    def test_untrained_iron_and_resource_defer_not_negative(self):
        r = dict(actual_fit_calls=2, complete=True, target='Iron', trained_targets=['Time'])
        self.assertEqual(classify_result(r), 'TARGET_NOT_TRAINED')
        r['actual_fit_calls'] = 0
        self.assertEqual(classify_result(r), 'NOT_RUN_RESOURCE_OR_SOURCE_ONLY')
        r['implementation_error'] = True
        self.assertEqual(classify_result(r), 'IMPLEMENTATION_INVALID')

    def test_valid_negative_uses_matched_final_target(self):
        r = dict(actual_fit_calls=2, complete=True, target='Time', trained_targets=['Time'],
                 boundary_pass=True, matched_comparison_pass=True, delta_vs_parent=.02)
        self.assertEqual(classify_result(r), 'VALID_LOCAL_NEGATIVE')
        r['complete'] = False
        self.assertEqual(classify_result(r), 'PARTIAL_NOT_FAMILY_REWARD')

    def test_generic_filename_and_answer_hash_do_not_bind_receipt(self):
        with self.assertRaises(BoundaryError):
            submission_identity('a'*64, 'b'*64, 'c'*64, {'answer_sha256': 'a'*64, 'score': 96.5, 'source': 'user_reported'})
        result = submission_identity('a'*64, 'b'*64, 'c'*64, {'package_sha256': 'a'*64, 'score': 96.5, 'source': 'user_reported'})
        self.assertIn('ARCHIVE_ONLY', result['use'])


if __name__ == '__main__': unittest.main()
