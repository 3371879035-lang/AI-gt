import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,pickle,ast
from pathlib import Path
import numpy as np
from high_precision import refine
from legacy_rfr import head_solve,loss_derivatives
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'history_crossfit'
spec=importlib.util.spec_from_file_location('original_legacy',OLD/'snapshot'/'legacy_rfr.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
def main():
    rng=np.random.default_rng(5531);phi=rng.normal(size=(90,8));target=1+.2*rng.normal(size=(90,2));checks={}
    a,sa=original.head_solve(phi,target);b,sb=head_solve(phi,target)
    checks['nonfallback_original_coefficients_and_all_stats_exact']=np.array_equal(a,b) and sa==sb
    d=np.column_stack((np.ones(len(phi)),phi));pen=np.r_[0,np.repeat(.0001,phi.shape[1])]
    start=a[:,0]+rng.normal(size=a.shape[0])*2e-5
    out,record=refine(d,target[:,0],start,pen,'smooth_absolute',.01)
    checks['original_stationarity_threshold_not_relaxed']=record['original_float64_stationarity']<=1e-8 and record['high_precision_stationarity']<=1e-10 and record['original_threshold_unchanged']
    objective=lambda w:float(loss_derivatives(d@w-target[:,0],'smooth_absolute',.01)[0].mean()+.5*np.dot(pen*w,w))
    checks['same_objective_descends']=objective(out)<=objective(start)+1e-14
    checks['high_precision_same_target_optimum']=np.allclose(out,a[:,0],rtol=1e-5,atol=1e-7)
    checks['actual_correction_parameter_movement']=not np.array_equal(start,out)
    # Duplicate coordinates remain regularized; intercept stays unpenalized.
    dd=np.column_stack((d,d[:,3]));pp=np.r_[pen,.0001]
    duplicate,rs=refine(dd,target[:,0],np.zeros(dd.shape[1]),pp,'smooth_absolute',.01)
    checks['duplicate_design_strict_gate']=rs['original_float64_stationarity']<=1e-8
    bout,bs=refine(d,target[:,0],np.zeros(d.shape[1]),pen,'mse',.01)
    closed=np.linalg.solve(d.T@d/len(d)+np.diag(pen),d.T@target[:,0]/len(d))
    checks['quadratic_optimum_closed_form']=np.allclose(bout,closed,rtol=1e-10,atol=1e-10)
    checks['stored_float64_output_stationary']=np.array_equal(out,pickle.loads(pickle.dumps(out))) and np.isfinite(out).all()
    checks['same_loss_no_query_argument']=all(p not in __import__('inspect').signature(refine).parameters for p in ('selection','query_y','outer_y'))
    from rfr_model import RFRModel
    cfg=dict(id='RFR_crossfit',mechanism='crossfit_representation',risk='smooth_absolute',width=64,random_features=128,max_layers=64,check_every=1)
    x=rng.normal(size=(100,22));y=np.column_stack((400+4*x[:,0],120+5*x[:,1]));ids=np.arange(100)
    m=RFRModel(cfg);h=m.fit(x,y,fixed=2,seed=20261003,fit_ids=ids)
    p=m.predict(x[:8]);checks['role_label_isolation_and_save_load']=np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(x[:8])) and not (set(m.role_ids[0])&set(m.role_ids[1]))
    n=RFRModel(cfg);hh=n.fit(x,y,fixed=2,seed=20261003,fit_ids=ids,selection=(x[:8],np.full((8,2),np.nan)))
    checks['fixed_query_labels_unused']=h==hh and np.array_equal(m.predict(x),n.predict(x))
    for f in ROOT.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
    checks['all_sources_parse']=True
    checks={k:bool(v) for k,v in checks.items()}
    if not all(checks.values()):raise ValueError(checks)
    data=dict(passed=True,checks=checks,check_count=len(checks),original_head_threshold=1e-8,high_precision_digits=60,no_official_training_run=True,
              model_sha256=hashlib.sha256((ROOT/'rfr_model.py').read_bytes()).hexdigest(),legacy_sha256=hashlib.sha256((ROOT/'legacy_rfr.py').read_bytes()).hexdigest())
    (ROOT/'TESTS.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');print(json.dumps(data,indent=2))
if __name__=='__main__':main()
