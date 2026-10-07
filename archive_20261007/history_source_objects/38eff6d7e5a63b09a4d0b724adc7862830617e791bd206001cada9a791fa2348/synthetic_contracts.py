"""Finite synthetic fit-world/solver/structure/replay contracts."""
import os,sys,pathlib,json,subprocess,hashlib
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import adaptive_hinge as m
import numpy as np
from threadpoolctl import threadpool_info
HERE=pathlib.Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(319);x=rng.uniform(-2,2,(132,22));x[:,21]=rng.integers(1,4,len(x));names=['f'+str(i) for i in range(21)]+['spout_no'];y=np.c_[500+2*x[:,0],120+16*np.maximum(x[:,0],0)*np.maximum(x[:,1],0)+5*np.maximum(x[:,2]-.3,0)];parent=np.c_[np.full(len(x),510.),np.full(len(x),99.)];checks={};reports={};c=dict(max_growth=3,min_support=6,shortlist=2)
    def check(name,value):
        if not bool(value):raise AssertionError(name)
        checks[name]=True
    for arm in ('additive','interaction'):
        out=m.fit_predict({**c,'arm':arm},x[:96],y[:96],parent[:96],x[96:],parent[96:],names,21,selection_y=y[96:]);model=out['model'];pred=out['prediction'];tag=arm+'_';reports[arm]=dict(settings=out['selected_settings'],LP_calls=out['actual_LP_calls'],curves=out['curves'],diagnostics=out['diagnostics'])
        check(tag+'positive_finite_Iron_exact',np.isfinite(pred).all() and (pred>0).all() and np.array_equal(pred[:,0],parent[96:,0]))
        changed=parent[96:].copy();changed[:,1]*=8;check(tag+'parent_Time_independent',np.array_equal(pred[:,1],model.predict(x[96:],changed)[:,1]))
        check(tag+'batch_invariance',np.allclose(pred,np.concatenate([model.predict(x[j:j+1],parent[j:j+1]) for j in range(96,132)]),rtol=0,atol=1e-10))
        check(tag+'physical_fit_floor',model.raw_predict(x[:96]).min()>=m.FLOOR-1e-6)
        check(tag+'solver_all_primal_dual_objective_certificates',all(v['max_primal_violation']<=2e-7 and v['dual_gap_abs']<=2e-7 and v['objective_abs_agreement']<=2e-7 for v in out['solver_records']))
        check(tag+'finite_LP_budget',out['actual_LP_calls']<=349)
        check(tag+'legal_factor_degrees',all(len(t)<=(1 if arm=='additive' else 2) and len({f[3] for f in t})==len(t) for t in model.terms))
        refit=m.fit_predict({**c,'arm':arm},x[:96],y[:96],parent[:96],x[96:],parent[96:],names,21,selected_settings=out['selected_settings']);check(tag+'own_same_fit_refit',np.array_equal(refit['prediction'],pred))
        mutated=y[96:].copy();mutated[:,1]+=50;other=m.fit_predict({**c,'arm':arm},x[:96],y[:96],parent[:96],x[96:],parent[96:],names,21,selection_y=mutated)
        check(tag+'inner_labels_only_checkpoint',out['solver_records']==other['solver_records'] and all(a['fit_time_mae_min']==b['fit_time_mae_min'] and a.get('structure_event')==b.get('structure_event') for a,b in zip(out['curves'],other['curves'])))
        check(tag+'prep_current_fit_only',np.array_equal(model.prep.median,m.Prep(x[:96],names).median) and model.fit_digest==hashlib.sha256(model.prep.transform(x[:96]).tobytes()).hexdigest())
        forward=[v['fit_time_mae_min'] for v in out['curves'] if v['stage']!='backward_delete'];check(tag+'forward_monotone_fit_LAD',all(b<=a+1e-7 for a,b in zip(forward,forward[1:])))
        path=HERE/(arm+'_synthetic.pkl');model.save(path);check(tag+'same_process_cold',np.array_equal(m.Model.load(path).predict(x[96:],parent[96:]),pred));np.save(HERE/'synthetic_X.npy',x[96:]);np.save(HERE/'synthetic_parent.npy',parent[96:]);np.save(HERE/(arm+'_expected.npy'),pred)
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),'--cold',arm],capture_output=True,text=True,encoding='utf-8');check(tag+'fresh_process_cold',cp.returncode==0 and np.array_equal(np.load(HERE/(arm+'_fresh.npy')),pred))
    # Primitive conditional dictionary differs from fixed tensor materialization.
    prep=m.Prep(x[:96],names);z=prep.transform(x[:96]);term=((0,0.,1,prep.field_ids[0]),);terms=[(),term];raw=m.raw_basis(z,terms);mean=np.r_[0.,raw[:,1].mean()];scale=np.r_[1.,raw[:,1].std()];a=m.normalized_basis(z,terms,mean,scale);truth=(y[:96,1]-y[:96,1].mean())/y[:96,1].std()
    full,count=m.screen_candidates(z,prep,terms,raw,a,truth,{**m.DEFAULTS,**c,'shortlist':4,'arm':'interaction'},None);add,addcount=m.screen_candidates(z,prep,terms,raw,a,truth,{**m.DEFAULTS,**c,'shortlist':4,'arm':'additive'},None)
    check('interaction_parent_candidates_present',count>addcount)
    check('additive_only_root_growth',all(v['parent']==0 for v in add))
    check('shortlist_bound',len(full)<=4)
    # A field's two hinges reconstruct a linear effect; multiplication retains
    # continuous values and distinct field conditional support.
    v=np.array([[-2.,-1.],[0.,2.],[3.,4.]]);p=m.factor_values(v,(0,0.,1,0));n=m.factor_values(v,(0,0.,-1,0));check('hinge_pair_linear_identity',np.array_equal(p-n,v[:,0]))
    check('hinge_product_response',np.array_equal(m.raw_basis(v,[(),((0,0.,1,0),(1,0.,1,1))])[:,1],np.array([0.,0.,12.])))
    unknown=np.full((1,22),9.);check('nominal_unknown_reserved',prep.transform(unknown)[0,-1]==1)
    for label,fn in [('bool_seed',lambda:m.validate({},True,None)),('fractional_seed',lambda:m.validate({},1.5,None)),('fractional_epoch',lambda:m.validate({},21,{**m.DEFAULTS,'epochs':1.5,'forward_steps':1,'prune_steps':0})),('over_growth_cap',lambda:m.validate({'max_growth':13},21,None)),('bad_prune_clock',lambda:m.validate({},21,{**m.DEFAULTS,'epochs':1,'forward_steps':0,'prune_steps':1}))]:
        try:fn();passed=False
        except ValueError:passed=True
        check(label+'_rejected',passed)
    check('numerical_native_threads_one',all(v['num_threads']==1 for v in threadpool_info()))
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(dict(status='PASS',count=len(checks),checks=checks,synthetic_only=True,official_data_model_loaded=False,arms=reports),indent=2,allow_nan=False)+'\n','utf-8');print(json.dumps(dict(status='PASS',count=len(checks),settings={a:v['settings'] for a,v in reports.items()})))

if __name__=='__main__':
    if len(sys.argv)>1:
        arm=sys.argv[2];np.save(HERE/(arm+'_fresh.npy'),m.Model.load(HERE/(arm+'_synthetic.pkl')).predict(np.load(HERE/'synthetic_X.npy'),np.load(HERE/'synthetic_parent.npy')))
    else:main()
