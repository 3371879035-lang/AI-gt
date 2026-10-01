import copy,unittest
import exploration as e
class PrefixPolicyContracts(unittest.TestCase):
 def node(self,i,module,delta,seconds=1.):return dict(job_id=str(i),experiment_id='e'+str(i),module=module,fold='dev'+str(i%3),seed=1,finished_at=f'{i:04d}',seconds=seconds,score_delta_vs_same_local_parent=delta)
 def test_suffix_outcomes_cannot_change_prefix_ordering(self):
  prefix=[self.node(1,'warm_sharpness.py',.02),self.node(2,'context_attention.py',-.2)]
  a=[self.node(3,'warm_sharpness.py',.1),self.node(4,'new.py',-5)]
  b=copy.deepcopy(a)
  for v in b:v['score_delta_vs_same_local_parent']*=-999
  for policy in ('prefix_exploitation','protected_unseen','stall_escape'):
   s=e.prefix_stats(prefix);self.assertEqual([v['job_id'] for v in e.order_nodes(a,s,policy)],[v['job_id'] for v in e.order_nodes(b,s,policy)])
 def test_replay_respects_completion_cost_and_zero_parent(self):
  v=[self.node(1,'a.py',.1,2),self.node(2,'b.py',.2,2)]
  r=e.replay(v,3);self.assertEqual(r['best_completed_parent_delta'],.1);self.assertAlmostEqual(r['normalized_positive_best_area'],.1/3)
  self.assertEqual(e.replay([self.node(3,'a.py',-1)],2)['normalized_positive_best_area'],0)
 def test_selected_policy_is_actual_replay_winner(self):
  prefix=[self.node(i,'warm_sharpness.py',.1) for i in range(3)]
  suffix=[self.node(3,'new.py',-1),self.node(4,'warm_sharpness.py',.05),self.node(5,'new.py',-1)]
  s=e.analyze(prefix+suffix);self.assertEqual(s['selected_policy'],'prefix_exploitation')
  self.assertEqual(len(s['prefix_job_ids']),3);self.assertFalse(s['full_paper_implementation'])
 def test_official_score_fields_do_not_affect_reward(self):
  jobs=[self.node(i,'warm_sharpness.py' if i%2 else 'new.py',.01 if i%2 else -.3) for i in range(8)]
  a=e.analyze(jobs)
  for v in jobs:v['official_score']=100;v['score']=99
  self.assertEqual(a,e.analyze(jobs))
if __name__=='__main__':unittest.main()
