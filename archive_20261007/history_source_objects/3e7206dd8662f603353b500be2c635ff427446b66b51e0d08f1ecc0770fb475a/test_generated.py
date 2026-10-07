"""Stdlib syntax and algebra contracts; no numerical imports or fitting."""
import ast,json,pathlib,hashlib,unittest
P=pathlib.Path(__file__).resolve().parent
class Contracts(unittest.TestCase):
 def test_syntax(self):
  for name in ['main.py','actual_engineering/run.py']:ast.parse((P/name).read_text(encoding='utf-8'))
 def test_variance_algebra(self):
  rows=[[1,2],[3,4],[1,2],[3,4]]
  def variance(rs):return [sum((r[k]-sum(t[k] for t in rs)/len(rs))**2 for r in rs)/len(rs) for k in range(2)]
  self.assertEqual(variance(rows[:2]),variance(rows[2:]));self.assertEqual(variance([[1,1],[1,1]]),[0,0])
 def test_science_boundaries(self):
  s=(P/'main.py').read_text(encoding='utf-8');self.assertNotIn('np.load(',s);self.assertNotIn('subprocess',s);self.assertIn('penalty.detach()',s);self.assertIn('counts.min()<16',s);self.assertIn('selection_patience=32',s);self.assertIn('isinstance(selected_settings',s)
 def test_helper_boundary(self):
  s=(P/'actual_engineering/run.py').read_text(encoding='utf-8');self.assertIn('worker.learning_calls(',s);self.assertIn('np.isnan(y[va]).all()',s);self.assertIn('decoder.selective_targets(',s);self.assertIn("persist_stage(self.module,result",s);self.assertIn('steps>256',s);self.assertIn('ROOT_GATE.json',s)
 def test_ancestry_bytes(self):
  a=json.loads((P/'actual_engineering/ANCESTRY_BINDINGS.json').read_text())
  for n in ('resource_guard.py','cold_attempts.py','execution_mutex.py'):self.assertEqual(hashlib.sha256((P/'actual_engineering'/n).read_bytes()).hexdigest(),a[n]['sha256'])
