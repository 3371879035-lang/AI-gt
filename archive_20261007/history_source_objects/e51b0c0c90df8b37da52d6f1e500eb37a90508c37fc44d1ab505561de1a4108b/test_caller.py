"""Necessary changed interface replay, no scientific imports or subprocess."""
import ast,pathlib,json,hashlib,os,types,tempfile,importlib.util
H=pathlib.Path(__file__).resolve().parent;P=H.parent
spec=importlib.util.spec_from_file_location('qualification',P/'runtime_contract.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
tree=ast.parse((H/'run.py').read_text());wanted={'sha','json_scalar','write','verify_persisted','persist_stage','StagePersistProxy'}
nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted];ns=dict(pathlib=pathlib,json=json,hashlib=hashlib,os=os,qualification=q);exec(compile(ast.Module(body=nodes,type_ignores=[]),'isolated caller','exec'),ns)
class FakeNP:
 def save(self,p,value):pathlib.Path(p).write_text(json.dumps(value),'utf-8')
 def savez(self,p,**value):pathlib.Path(p).write_text(json.dumps(value),'utf-8')
class FakeModel:
 def save(self,p):pathlib.Path(p).write_text('GENERATED_FAKE_NOT_ACTUAL_MODEL','utf-8')
 def predict(self,x,parent):return parent
result={'model':FakeModel(),'terminal_model':FakeModel(),'curves':[{'epoch':0}],'diagnostics':{'optimizer_updates':0,'actual_passes':0,'training_VJP_calls':0},'selected_settings':{'arm':'unadapted','epochs':0}}
module=types.SimpleNamespace(np=FakeNP(),fit_predict=lambda *a,**k:result);groups=[]
with tempfile.TemporaryDirectory(dir=H) as tmp:
 d=pathlib.Path(tmp);state={'phase':'input','completed_stages':[]}
 def probe(*args):
  stage='selection' if state['phase'].startswith('selection') else 'refit'
  assert (d/(stage+'_PERSISTED.json')).exists() and (d/(stage+'_QUALIFIED_DIAGNOSTICS.json')).exists();return {'mock':True,'extraVJPs':0}
 ns['fixed_probe_diagnostics']=probe;proxy=ns['StagePersistProxy'](module,d,state);args=({'arm':'unadapted'},[[1]],[[2,3]],[[2,3]],[[1]],[[2,3]],['spout_no'],2026100301)
 proxy.fit_predict(*args,selection_y=[[2,3]]);proxy.fit_predict(*args,selected_settings=result['selected_settings']);assert ns['verify_persisted'](d) and state['qualified_stages']==['selection','refit'];groups.append('zero_selected_ownrefit_models_saved_then_qualified_and_probed')
with tempfile.TemporaryDirectory(dir=H) as tmp:
 d=pathlib.Path(tmp);state={'phase':'input','completed_stages':[]};bad={**result,'diagnostics':{'optimizer_updates':1,'actual_passes':1,'training_VJP_calls':2}}
 module.fit_predict=lambda *a,**k:bad
 try:ns['StagePersistProxy'](module,d,state).fit_predict(*args,selection_y=[[2,3]])
 except ValueError:pass
 else:raise AssertionError('Malformedcurve qualified')
 assert (d/'selected.pt').exists() and (d/'selection_terminal.pt').exists() and (d/'selection_PERSISTED.json').exists() and not (d/'selection_QUALIFIED_DIAGNOSTICS.json').exists();groups.append('invalid_counter_curve_retained_before_assertion')
science=ast.parse((P/'main.py').read_text());threadnodes=[]
for n in science.body:
 text=ast.unparse(n)
 if isinstance(n,ast.Expr) and text=='torch.set_num_threads(1)' or isinstance(n,ast.Try) and 'set_num_interop_threads' in text or isinstance(n,ast.If) and 'get_num_threads' in ast.unparse(n.test):threadnodes.append(n)
assert len(threadnodes)==3
class FakeTorch:
 def __init__(self,interop,error=False):self.intra=2;self.interop=interop;self.error=error
 def set_num_threads(self,n):self.intra=n
 def set_num_interop_threads(self,n):
  if self.error:raise RuntimeError('generatedalreadyset')
  self.interop=n
 def get_num_threads(self):return self.intra
 def get_num_interop_threads(self):return self.interop
code=compile(ast.Module(body=threadnodes,type_ignores=[]),'isolated thread contract','exec')
for current,error,ok in ((2,False,True),(1,True,True),(2,True,False)):
 try:exec(code,{'torch':FakeTorch(current,error)})
 except RuntimeError:assert not ok
 else:assert ok
groups.append('actual_thread_AST_fails_closed_unknown_accepts_only_verified1')
s=(H/'run.py').read_text();assert 'len(b)!=276' in s and 'len(va)!=689' in s and '--preflight' in s and 'training_VJP_calls' in s and 'budget=1.4' in s
groups.append('static_dev0_originalworker_counter_and_preflight_contract')
report={'status':'GENERATED_CHANGED_CALLER_INTERFACES_PASS','groups':groups,'helper_sha256':hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),'main_sha256':hashlib.sha256((P/'main.py').read_bytes()).hexdigest(),'numeric_imports':0,'model_loads':0,'target_decodes':0,'fits':0,'process_launches':0,'scope':'Fake returnedstage plus isolated realthreadAST; resource reservation and8actualfreshcold remain deferred'}
(H/'GENERATED_CALLER_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
