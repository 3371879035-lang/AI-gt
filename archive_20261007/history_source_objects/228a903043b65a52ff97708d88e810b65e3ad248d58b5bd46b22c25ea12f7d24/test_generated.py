import importlib.util,pathlib,ast,types,unittest
P=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('lockedcontrol',P/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Contracts(unittest.TestCase):
 def test_locked_clock_and_reject_mutation(self):
  self.assertEqual(m.recipe({'arm':'control12'})['epochs'],12);self.assertEqual(m.recipe({'arm':'parent0'})['epochs'],0)
  for bad in [12.,True,11,13]:
   v=m.recipe({'arm':'control12'});v['epochs']=bad
   with self.assertRaises(ValueError):m.recipe({'arm':'control12'},v)
 def test_fixed_calls_no_query_labels_or_selection(self):
  calls=[]
  def fake(*a,**kw):
   calls.append(kw);n=kw['selected_settings']['epochs'];return dict(diagnostics={'optimizer_updates':n},selected_settings={'epochs':n},curves=[{'epoch':0},{'epoch':n}])
  saved=m._CACHE;m._CACHE=types.SimpleNamespace(FIXED={},guard=lambda callback:None,fit_predict=fake)
  try:
   settings=m.recipe({'arm':'control12'});out=m.fit_predict({'arm':'control12'},[],[],[],[],[],[],2026100301,selected_settings=settings)
   self.assertEqual(calls[0]['selection_y'],None);self.assertEqual(calls[0]['selected_settings'],{'arm':'detached','epochs':12});self.assertEqual(out['selected_settings'],settings)
  finally:m._CACHE=saved
 def test_exact_source_copy_and_no_top_import(self):
  import hashlib
  self.assertEqual(hashlib.sha256((P/'science/control_base.py').read_bytes()).hexdigest(),m.BASE_SHA)
  tree=ast.parse((P/'main.py').read_text());imports=[v for v in tree.body if isinstance(v,(ast.Import,ast.ImportFrom))];self.assertFalse(any('numpy' in ast.unparse(v) or 'torch' in ast.unparse(v) for v in imports))
 def test_dev1_and_budget_runtime_contract(self):
  s=(P/'actual_engineering/run.py').read_text();ast.parse(s)
  self.assertIn('data/parents_w07/dev1',s);self.assertIn('check_count',s);self.assertIn('4680',s);self.assertIn('worker.learning_calls',s);self.assertIn('np.isnan(y[va]).all()',s);self.assertIn('>24',s);self.assertIn('count!=(24',s)
  self.assertNotIn('finish_cold(',s[s.index('def actual_arm'):s.index('def resume_cold')])
