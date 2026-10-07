"""Locked dev0clock12 replication of unchanged unadapted episodic graph."""
import pathlib,hashlib,importlib.util
P=pathlib.Path(__file__).resolve().parent
BASE=P/'science/episodic_base.py'
EXPECTED='10e820fee7b81ddab3526af0e5c9e3c3aa75493dd07e7481fa6814813389c213'
_backend=None

def backend():
 global _backend
 if hashlib.sha256(BASE.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Original science drift')
 if _backend is None:
  spec=importlib.util.spec_from_file_location('immutable_episodic_base',BASE);_backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(_backend)
 return _backend

def __getattr__(name):
 if name in ('np','torch','Prep','Model','FIXED','Net'):return getattr(backend(),name)
 raise AttributeError(name)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
 if (selection_y is None)==(selected_settings is None):raise ValueError('Bookend selection XOR ownrefit')
 if set(config)!={'arm'} or config['arm'] not in ('parent0','unadapted12'):raise ValueError('Fixed replication arms')
 m=backend();n=0 if config['arm']=='parent0' else 12
 expected={**m.FIXED,'arm':'unadapted','epochs':n,'wrapper_arm':config['arm'],'clock_origin':'observed_dev0_unadapted_best12_fixed_before_dev1'}
 if selected_settings is not None and selected_settings!=expected:raise ValueError('Locked ownrefit settings')
 # BOTH originalworker stages invoke unchanged science ownrefit path at locked
 # clock; no dev1 inner labels reach optimization or checkpoint/stop choice.
 result=m.fit_predict({'arm':'unadapted'},x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings={**m.FIXED,'arm':'unadapted','epochs':n},callback=callback)
 if selection_y is not None:
  sy=m.np.asarray(selection_y,float)
  if sy.shape!=(len(query_x),2) or not m.np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Positive metric-only bookendlabels')
  result['curves'][0]['selection_time_mae_min']=float(abs(m.np.asarray(query_parent)[:,1]-sy[:,1]).mean())
  result['curves'][-1]['selection_time_mae_min']=float(abs(result['prediction'][:,1]-sy[:,1]).mean())
 result['selected_settings']=expected
 result['diagnostics'].update(locked_clock=n,dev1_labels_in_optimizer=False,dev1_clock_selection=False,original_full_source_sha256=EXPECTED,bookend_labels_only=selection_y is not None)
 return result
