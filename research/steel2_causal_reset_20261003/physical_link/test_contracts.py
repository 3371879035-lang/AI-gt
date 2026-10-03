import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,json,hashlib,subprocess,sys
from pathlib import Path
from gmdh_model import construct,split,fit_predict,Model
HERE=Path(__file__).parent
rng=np.random.default_rng(1729);x=rng.uniform(.5,2,(350,4));x[:,3]=rng.integers(1,4,len(x));names=['a','b','c','spout_no'];t=np.exp(3+.35*x[:,0]*x[:,1]+.15*x[:,2]);bi,ri=split(x)
a=construct(x,t,names,link='physical');b=construct(x,t,names,link='log');tests=[]
def check(name,condition):
 assert condition,name
 tests.append(name)
check('matched_covariates',a.state['features']==b.state['features'])
check('no_nominal_log',all(q['kind']=='nominal' for q in b.state['features'] if q['index']==3))
check('response_mismatch_synthetic',b.state['diagnostics']['errors']['fit']['mae']<a.state['diagnostics']['errors']['fit']['mae']*.2)
for m in (a,b):
 e=m.state['diagnostics']['errors'];check('weighted_fit_identity_'+m.state['link'],abs(e['fit']['mae']-(len(bi)*e['build']['mae']+len(ri)*e['regularity']['mae'])/len(x))<1e-10)
 p=HERE/(m.state['link']+'_SYNTHETIC_MODEL.json');m.save(p);check('cold_'+m.state['link'],np.array_equal(m.predict(x),Model.load(p).predict(x)))
changed=t.copy();changed[ri]*=1.1;c=construct(x,changed,names,link='log')
get=lambda m:[(n['id'],n['stats'],n['coef']) for n in m.state['diagnostics']['layers'][0]['candidate_bindings']]
check('regularity_not_coefficients',get(b)==get(c))
q=x[:2].copy();q[:,0]=0
try:b.predict(q)
except ValueError:tests.append('frozen_log_domain_failclosed')
else:raise AssertionError('query log domain')
y=np.column_stack([np.full(len(x),100.),t]);parent=np.column_stack([np.full(len(x),100.),np.full(len(x),30.)])
f=fit_predict({'link':'log'},x,y,parent,x[:8],parent[:8],names,1,selection_y=y[:8]);g=fit_predict({'link':'log'},x,y,parent,x[:8],parent[:8],names,2,selection_y=y[:8]*2)
check('query_labels_no_graph',f['model'].state==g['model'].state)
report=dict(status='PASS',tests=tests,physical=a.state['diagnostics'],log=b.state['diagnostics'],scope='synthetic mechanism example proves possible response mismatch only; does not prove real root cause')
(HERE/'TEST_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(dict(status='PASS',tests=tests,physical=a.state['diagnostics']['errors'],log=b.state['diagnostics']['errors'])))

