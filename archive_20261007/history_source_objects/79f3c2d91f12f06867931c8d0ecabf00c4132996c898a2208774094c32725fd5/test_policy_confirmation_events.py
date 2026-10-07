import sys,unittest,copy,json,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import exploration
import runner
ROOT=Path(__file__).resolve().parents[1]

def record(seed,split,history,gain,created):
    return dict(experiment_id='C',parent_id='P',parent_recipe_hash='parent',protocol_hash='protocol',source_hash='source',
        family='coupling',seed=seed,split=split,expected_splits=['a','b'],status='completed',protocol_valid=True,
        metrics=dict(train=.03,select=.04,test=.04-gain,parent_test=.04,direction='lower',unit='fraction',metric_name='wmape_time'),
        compute_cost=dict(wall_seconds=1.),structural_edit='channel coupling',hypothesis='new interactions',
        observed_history_ids=history,experiment_order=1,recipe_hash='recipe',mechanism_id='mechanism',created_at=created,
        selected_epochs=10)

class ConfirmationEventTests(unittest.TestCase):
    def test_later_feedback_keeps_original_node_and_outcome(self):
        first=[record(1,s,[],.001,'2026-10-01T01:00') for s in ('a','b')]
        later=[record(2,s,['C'],.002,'2026-10-01T02:00') for s in ('a','b')]
        original=exploration.make_nodes(first)['nodes'][0]
        result=exploration.make_nodes(first+later)
        self.assertEqual(len(result['nodes']),2);self.assertFalse(result['excluded'])
        base=next(n for n in result['nodes'] if n['node_id']=='C')
        self.assertEqual(base['gain'],original['gain']);self.assertEqual(base['evidence_hash'],original['evidence_hash'])
        confirm=next(n for n in result['nodes'] if n['node_id']!='C')
        self.assertEqual(confirm['depends_on'],['C']);self.assertEqual(confirm['confirmation_of'],'C')
    def test_conflict_still_excluded_and_same_prefix_aggregates(self):
        rows=[record(seed,s,[],.001,'same') for seed in (1,2) for s in ('a','b')]
        result=exploration.make_nodes(rows);self.assertEqual(result['nodes'][0]['seed_count'],2)
        changed=copy.deepcopy(rows[0]);changed['metrics']['test']=.01
        result=exploration.make_nodes(rows+[changed]);self.assertTrue(any('conflicting_run_identity' in e['reasons'] for e in result['excluded']))
        changed_rows=copy.deepcopy(rows);changed_rows[2]['recipe_hash']='different';changed_rows[3]['recipe_hash']='different'
        result=exploration.make_nodes(changed_rows);self.assertFalse(result['nodes']);self.assertTrue(any('seed_metadata_conflict' in e['reasons'] for e in result['excluded']))
    def test_pending_dependency_is_executable_after_confirmation(self):
        rows=[record(1,s,[],.001,'early') for s in ('a','b')]+[record(2,s,['C'],.002,'later') for s in ('a','b')]
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            path=Path(d)/'job.json';path.write_text(json.dumps(dict(experiment_id='prepare',family='parent_build',observed_history_ids=['C'],mechanism_parent_experiment='C',parent_id='P',parent_recipe_hash='parent',protocol_hash='protocol',mechanism_id='prepare',config={},component_edits=['contract'],estimated_cost_seconds=10)),'utf-8')
            self.assertEqual(exploration.rank_pending([path],exploration.default_policy(),rows),[path])

    def test_preparation_completion_required_without_waiting(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=ROOT) as d,patch.object(runner,'ROOT',Path(d)):
            job={'parent_preparation_job':'prepare'}
            self.assertFalse(runner.prerequisites_ready(job))
            path=Path(d)/'artifacts/prepare/DONE.json';runner.save(path,dict(status='completed'))
            self.assertFalse(runner.prerequisites_ready(job))
            runner.save(path,dict(status='completed',historical_confirmation_preparation_only=True))
            self.assertTrue(runner.prerequisites_ready(job))
            with self.assertRaises(ValueError):runner.prerequisites_ready({'parent_preparation_job':'../other'})

if __name__=='__main__':unittest.main()
