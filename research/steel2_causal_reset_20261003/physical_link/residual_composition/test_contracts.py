import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,json,importlib.util,sys,subprocess
from pathlib import Path
from gmdh_model import construct,split,Model,fit_predict,design
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('old',HERE.parent/'gmdh_model.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
rng=np.random.default_rng(99);x=rng.uniform(.5,2,(400,7));names=[f'f{i}' for i in range(6)]+['spout_no'];x[:,-1]=rng.integers(1,4,len(x));t=40+2*x[:,:6].sum(1)+4*(x[:,0]-1.2)**2*(x[:,1]-1.2)**2+3*(x[:,2]-1.2)**2*(x[:,3]-1.2)**2
bi,ri=split(x);control=construct(x,t,names);previous=old.construct(x,t,names);m=construct(x,t,names,mechanism='residual');tests=[]
def check(n,c):
 assert c,n
 tests.append(n)
check('exact_replacement_control_predictions',np.array_equal(control.predict(x),previous.predict(x)))
a=dict(control.state);b=dict(previous.state)
for k in ('schema','mechanism','accepted'):a.pop(k,None);b.pop(k,None)
check('exact_replacement_graph_and_diagnostics',a==b)
check('matched_features_and_build_split',control.state['features']==m.state['features'])
check('accepted_strict_regularity_descent',all(l['after_regular_mae']<l['before_regular_mae']-1e-10 for l in m.state['diagnostics']['layers'] if l['accepted']))
check('residual_target_identity',all(l['residual_target_identity_max_abs']<1e-12 for l in m.state['diagnostics']['layers']))
f=m.features(x);values={f'x{i}':f[:,i] for i in range(f.shape[1])};full=np.column_stack([np.ones(len(x)),f])@m.state['affine']
for n in m.state['nodes']:
 d,_=design(values[n['parents'][0]],values[n['parents'][1]],n['stats']);values[n['id']]=d@np.asarray(n['coef'])
for ident in m.state['accepted']:full=full+values[ident]
check('cumulative_serving_function_identity',np.array_equal(m.decode(full),m.predict(x)))
changed=t.copy();changed[ri]+=x[ri,0];r=construct(x,changed,names,mechanism='residual')
get=lambda m:[(n['id'],n['stats'],n['coef']) for n in m.state['diagnostics']['layers'][0]['candidate_bindings']]
check('reg_labels_not_first_stage_coefficients',get(m)==get(r))
y=np.column_stack([np.full(len(x),100.),t]);par=np.column_stack([np.full(len(x),100.),np.full(len(x),40.)])
a=fit_predict({'mechanism':'residual'},x,y,par,x[:8],par[:8],names,1,selection_y=y[:8]);b=fit_predict({'mechanism':'residual'},x,y,par,x[:8],par[:8],names,2,selection_y=y[:8]*2)
check('query_labels_seed_independent',a['model'].state==b['model'].state)
s=HERE/'SYNTHETIC_MODEL.json';m.save(s);check('same_process_cold',np.array_equal(Model.load(s).predict(x),m.predict(x)))
np.savez(HERE/'SYNTHETIC_INPUT.npz',X=x,expected=m.predict(x))
code="import numpy as n;from gmdh_model import Model;d=n.load('SYNTHETIC_INPUT.npz');assert n.array_equal(Model.load('SYNTHETIC_MODEL.json').predict(d['X']),d['expected'])"
cp=subprocess.run([sys.executable,'-X','utf8','-B','-c',code],cwd=HERE,capture_output=True,text=True);check('fresh_process_cold',cp.returncode==0)
s=json.loads(json.dumps(m.state));s['affine'][0]=-1e9
try:Model(s).predict(x)
except ValueError:tests.append('positive_serving_failclosed_no_fallback')
else:raise AssertionError('negative accepted')
report=dict(status='PASS',tests=tests,replacement=control.state['diagnostics']['errors'],residual=m.state['diagnostics']['errors'],accepted=m.state['accepted'],scope='synthetic only; boosting historical overlap acknowledged')
(HERE/'TEST_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
