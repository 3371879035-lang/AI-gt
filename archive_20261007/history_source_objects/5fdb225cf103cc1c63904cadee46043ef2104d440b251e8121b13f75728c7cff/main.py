"""Existing detached-control locked-clock replication, no new architecture.
No numerical import on module import. Actual execution requires external root gate.
"""
import pathlib,hashlib,importlib.util
P=pathlib.Path(__file__).resolve().parent
BASE_SHA='63e27f9491dc09f53110b526f38a1e79092185b86ad256e404b90078f1ba7a6a'
CLOCKS={'parent0':0,'control12':12}
_CACHE=None
def base():
 global _CACHE
 path=P/'science/control_base.py'
 if hashlib.sha256(path.read_bytes()).hexdigest()!=BASE_SHA:raise ValueError('Immutable existing control source drift')
 if _CACHE is None:
  spec=importlib.util.spec_from_file_location('_locked_fishr_control',path);_CACHE=importlib.util.module_from_spec(spec);spec.loader.exec_module(_CACHE)
 return _CACHE
def __getattr__(name):
 if name in ('np','Prep'):return getattr(base(),name)
 raise AttributeError(name)
class Model:
 @classmethod
 def load(cls,path):return base().Model.load(path)
def recipe(config,selected_settings=None):
 if not isinstance(config,dict) or set(config)!={'arm'} or config['arm'] not in CLOCKS:raise ValueError('Only immutable parent0/control12 pair')
 fixed={'arm':config['arm'],'epochs':CLOCKS[config['arm']],'clock_origin':'Completed dev0 detached selected12; dev1 never chooses'}
 if selected_settings is not None:
  epoch=selected_settings.get('epochs')
  if isinstance(epoch,bool) or not isinstance(epoch,int) or selected_settings!=fixed:raise ValueError('Exact locked integer clock/recipe required')
 return fixed
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 if (selection_y is None)==(selected_settings is None):raise ValueError('Selection-call labels XOR ownfitsettings')
 fixed=recipe(config,selected_settings);m=base();m.guard(callback)
 if selection_y is not None:
  inner=m.np.asarray(selection_y,float)
  if inner.shape!=(len(query_x),2) or not m.np.isfinite(inner).all() or (inner<=0).any():raise ValueError('Positive metric-only innerlabels')
 # Both originalworker calls are fixed-prefix fits. No querytarget reaches base.
 settings={**m.FIXED,'arm':'detached','epochs':fixed['epochs']}
 result=m.fit_predict({'arm':'detached'},x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=settings,callback=callback)
 if result['diagnostics']['optimizer_updates']!=fixed['epochs'] or result['selected_settings']['epochs']!=fixed['epochs']:raise ValueError('Fixed update count violated')
 if selection_y is not None:
  result['curves'][0]['selection_time_mae_min']=float(abs(m.np.asarray(query_parent)[:,1]-inner[:,1]).mean())
  result['curves'][-1]['locked_terminal_inner_mae_min']=float(abs(result['prediction'][:,1]-inner[:,1]).mean())
 result['selected_settings']=fixed
 result['diagnostics'].update(clock_locked_from_dev0=True,dev1_labels_in_checkpoint_or_stop=False,selection_labels_used_for_checkpoint_and_stop=False,query_labels_used_only_terminal_descriptive_metric=selection_y is not None,new_architecture=False,no_intermediate_inner_values_generated=True)
 return result
