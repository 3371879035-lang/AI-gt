"""Bounded synthetic contracts only; no official data/model access."""
import os,sys,pathlib,json,subprocess,copy
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import leaf_competition as m
import numpy as np
import torch
HERE=pathlib.Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(816);x=rng.normal(size=(72,22));x[:,21]=rng.integers(1,4,72);names=['f'+str(i) for i in range(21)]+['spout_no'];y=np.c_[500+2*x[:,0],100+8*(x[:,0]>0)-6*(x[:,1]>0)+3*x[:,2]];parent=np.c_[np.full(72,510.),np.full(72,99.)];checks={}
    def check(name,value):
        if not bool(value):raise AssertionError(name)
        checks[name]=True
    prep=m.Prep(x[:52],names);z=prep.transform(x[:52]);c={**m.DEFAULTS,'trees':8,'depth':3,'max_epochs':3,'patience':3,'batch_size':32};uniform=m.Net(z,{**c,'arm':'uniform'},31);comp=m.Net(z,{**c,'arm':'competition'},31);q=torch.from_numpy(z)
    check('identical_all_initial_parameters',all(torch.equal(a,b) for a,b in zip(uniform.state_dict().values(),comp.state_dict().values())))
    check('identical_initial_function',torch.equal(uniform(q)[0],comp(q)[0]))
    route=comp(q)[1];check('hard_one_hot_leaf_routing',bool(((route==0)|(route==1)).all()) and bool((route.sum(-1)==1).all()))
    with torch.no_grad():comp.leaf_weight.copy_(torch.randn_like(comp.leaf_weight))
    value,r,w,member=comp(q);check('leaf_competition_changes_output',float((value-uniform(q)[0]).abs().max())>1e-5);check('convex_member_hull',bool(((value>=member.min(1).values-1e-6)&(value<=member.max(1).values+1e-6)).all()))
    check('weights_probability',torch.allclose(w.sum(1),torch.ones(len(w))) and bool((w>0).all()))
    check('weights_are_context_dependent',float(w.std(0).max())>1e-4)
    # STE forward is hard. Its split backward is deliberately a surrogate.
    comp.zero_grad();comp(q)[0].sum().backward();check('all_four_parameter_classes_active',all(float(getattr(comp,k).grad.abs().max())>0 for k in ('selectors','thresholds','leaf','leaf_weight')))
    for arm in ('uniform','competition'):
        out=m.fit_predict({**c,'arm':arm},x[:52],y[:52],parent[:52],x[52:],parent[52:],names,31,selection_y=y[52:]);model=out['model'];pred=out['prediction'];tag=arm+'_'
        check(tag+'positive_finite_Iron_exact',np.isfinite(pred).all() and (pred>0).all() and np.array_equal(pred[:,0],parent[52:,0]))
        mutated=parent[52:].copy();mutated[:,1]*=7;check(tag+'parent_Time_independent',np.array_equal(pred[:,1],model.predict(x[52:],mutated)[:,1]))
        check(tag+'batch_invariant',np.allclose(pred,np.concatenate([model.predict(x[j:j+1],parent[j:j+1]) for j in range(52,72)]),atol=1e-6,rtol=0))
        check(tag+'finite_curves_and_selected_epoch',len(out['curves'])<=4 and 0<=out['selected_settings']['epochs']<=3)
        changed=y[52:].copy();changed[:,1]+=40;second=m.fit_predict({**c,'arm':arm},x[:52],y[:52],parent[:52],x[52:],parent[52:],names,31,selection_y=changed)
        # Inner labels choose a checkpoint but cannot change any training trajectory.
        check(tag+'inner_labels_only_checkpoint',all(a['fit_time_mae_min']==b['fit_time_mae_min'] and a['diagnostics']==b['diagnostics'] for a,b in zip(out['curves'],second['curves'])))
        refit=m.fit_predict({**c,'arm':arm},x[:52],y[:52],parent[:52],x[52:],parent[52:],names,31,selected_settings=out['selected_settings']);check(tag+'own_refit_same_fit_checkpoint',np.array_equal(refit['prediction'],pred))
        path=HERE/(arm+'_synthetic.pt');model.save(path);check(tag+'same_process_cold',np.array_equal(m.Model.load(path).predict(x[52:],parent[52:]),pred));np.save(HERE/'synthetic_X.npy',x[52:]);np.save(HERE/'synthetic_parent.npy',parent[52:]);np.save(HERE/(arm+'_expected.npy'),pred)
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),'--cold',arm],capture_output=True,text=True,encoding='utf-8');check(tag+'fresh_process_cold',cp.returncode==0 and np.array_equal(np.load(HERE/(arm+'_fresh.npy')),pred))
        check(tag+'uniform_weight_scope',model.diagnostics(x[52:])['weight_deviation_uniform_mean']==0 if arm=='uniform' else True)
    # Preprocessing and threshold origin use only current-fit X.
    check('unknown_category_reserved',prep.transform(np.full((1,22),9.))[:,len(prep.numeric)+len(prep.categories)][0]==1)
    check('query_X_does_not_change_preprocessor',np.array_equal(prep.median,m.Prep(x[:52],names).median))
    for label,fn in [('bool_seed',lambda:m.validate({},True,None)),('fractional_seed',lambda:m.validate({},2.1,None)),('fractional_epoch',lambda:m.validate({},31,{**m.DEFAULTS,'epochs':1.2})),('over_budget',lambda:m.validate({'max_epochs':201},31,None))]:
        try:fn();passed=False
        except ValueError:passed=True
        check(label+'_rejected',passed)
    check('native_thread_one',torch.get_num_threads()==1)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(dict(status='PASS',official_data_loaded=False,synthetic_only=True,checks=checks,count=len(checks)),indent=2)+'\n','utf-8');print(json.dumps(dict(status='PASS',count=len(checks))))

if __name__=='__main__':
    if len(sys.argv)>1:
        arm=sys.argv[2];np.save(HERE/(arm+'_fresh.npy'),m.Model.load(HERE/(arm+'_synthetic.pt')).predict(np.load(HERE/'synthetic_X.npy'),np.load(HERE/'synthetic_parent.npy')))
    else:main()
