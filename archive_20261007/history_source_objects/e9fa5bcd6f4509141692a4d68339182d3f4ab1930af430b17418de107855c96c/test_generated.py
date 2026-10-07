"""Pure stdlib wrapper bookkeeping only; no numerical or actual fit."""
import pathlib,importlib.util,types,json,hashlib,ast
P=pathlib.Path(__file__).resolve().parent;spec=importlib.util.spec_from_file_location('wrapper',P/'main.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
class Flag:
 def __init__(self,v):self.v=v
 def all(self):return self.v
 def any(self):return self.v
class Series(list):
 def __sub__(self,b):return Series([a-c for a,c in zip(self,b)])
 def __abs__(self):return Series([abs(v) for v in self])
 def mean(self):return sum(self)/len(self)
class Matrix(list):
 @property
 def shape(self):return (len(self),2)
 def __getitem__(self,k):
  if isinstance(k,tuple):return Series([row[k[1]] for row in self])
  return super().__getitem__(k)
 def __le__(self,v):return Flag(any(a<=v for row in self for a in row))
np=types.SimpleNamespace(asarray=lambda v,t=None:v,isfinite=lambda v:Flag(True));calls=[]
def fake(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
 calls.append(kwargs);n=kwargs['selected_settings']['epochs']
 return {'prediction':query_parent,'model':'GENERATED_SENTINEL','terminal_model':'GENERATED_SENTINEL','curves':[{'epoch':i,'training_VJP_calls':2} if i else {'epoch':0} for i in range(n+1)],'diagnostics':{'optimizer_updates':n,'actual_passes':n,'training_VJP_calls':2*n}}
w._backend=types.SimpleNamespace(FIXED={'max_epochs':128},np=np,fit_predict=fake);groups=[]
for arm,n in (('parent0',0),('unadapted12',12)):
 y=Matrix([[1,11],[1,21]]);parent=Matrix([[1,10],[1,20]]);args=({'arm':arm},[[1],[2]],y,parent,[[1],[2]],parent,['spout_no'],2026100301)
 selected=w.fit_predict(*args,selection_y=y);assert calls[-1]['selection_y'] is None and calls[-1]['selected_settings']['epochs']==n
 final=w.fit_predict(*args,selected_settings=selected['selected_settings']);assert calls[-1]['selection_y'] is None and final['selected_settings']==selected['selected_settings']
 assert selected['curves'][0]['selection_time_mae_min']==1 and selected['curves'][-1]['selection_time_mae_min']==1
 assert 'selection_time_mae_min' not in final['curves'][0]
 groups.append(arm+'_both_bookends_fixed_no_dev1labels_to_backend')
try:w.fit_predict(*args,selected_settings={**selected['selected_settings'],'epochs':11})
except ValueError:pass
else:raise AssertionError('Clockmutation')
groups.append('clockrecipe_mutation_failclosed')
assert hashlib.sha256((P/'science/episodic_base.py').read_bytes()).hexdigest()==w.EXPECTED
s=(P/'actual_engineering/run.py').read_text();assert 'len(a)!=1101' in s and 'len(tr)!=1377' in s and 'len(va)!=688' in s and 'check_count' in s and '4680' in s and 'training_VJP_calls' in s
for f in P.rglob('*.py'):ast.parse(f.read_text())
groups.append('immutable_fullscience_and_dev1caller_static')
report={'status':'GENERATED_LOCKED_WRAPPER_PASS','groups':groups,'officialfits':0,'numeric_imports':0,'model_loads':0,'actual_spawn':0,'main_sha256':hashlib.sha256((P/'main.py').read_bytes()).hexdigest(),'helper_sha256':hashlib.sha256((P/'actual_engineering/run.py').read_bytes()).hexdigest(),'scope':'Fake returnedstate only; not numericprediction or actualcold evidence'}
(P/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');(P/'actual_engineering/GENERATED_CALLER_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
