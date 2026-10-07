import hashlib,json,pathlib,tempfile
import main as m
np=m.np
def main():
    rng=np.random.default_rng(73);x=rng.normal(size=(144,5));x[:,4]=np.arange(144)%3;names=['a','b','c','d','spout_no'];latent=rng.normal(size=144)
    p=np.c_[np.full(144,500.),np.full(144,100.)];y=p.copy();y[:,0]+=30*latent;y[:,1]+=12*latent+4*x[:,0]
    targets={}
    for arm in ('observed_iron','zero_privilege'):
        c={**m.DEFAULTS,'arm':arm};soft,trace=m.soft_targets(c,x[:96],y[:96],names,7);targets[arm]=soft
        changed=y[:96].copy();changed[0,1]+=25;other,_=m.soft_targets(c,x[:96],changed,names,7);assert soft[0]==other[0]
        assert all(v['Time_label_overlap']==0 for v in trace) and sum(v['privileged_hold_Iron_rows'] for v in trace)==96
        selected=m.fit_predict({'arm':arm},x[:96],y[:96],p[:96],x[96:128],p[96:128],names,7,selection_y=y[96:128]);assert len(selected['curves'])==81 and selected['learned_model'] is not None
        assert np.array_equal(selected['prediction'][:,0],p[96:128,0])
        fixed={**selected['selected_settings'],'epochs':8};refit=m.fit_predict({'arm':arm},x[:128],y[:128],p[:128],x[128:],p[128:],names,7,selected_settings=fixed)
        assert refit['diagnostics']['fit_rows']==128 and len(refit['curves'])==9 and len(refit['model'].student.estimators_)==8
        assert refit['diagnostics']['soft_target_sha256']!=selected['diagnostics']['soft_target_sha256']
        assert np.allclose(refit['model'].predict(x[128:129],p[128:129]),refit['prediction'][:1],rtol=0,atol=1e-12)
        with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as raw:
            path=pathlib.Path(raw)/'model.pkl';refit['model'].save(path);assert np.array_equal(m.Model.load(path).predict(x[128:],p[128:]),refit['prediction'])
            full=selected['learned_model'];full.save(path);assert np.array_equal(m.Model.load(path).predict(x[96:128],p[96:128]),full.predict(x[96:128],p[96:128]))
    assert not np.array_equal(targets['observed_iron'],targets['zero_privilege'])
    # Exported serving feature width is raw-X encoding only, no observed target.
    assert refit['model'].student.n_features_in_==refit['model'].prep.transform(x[:2]).shape[1]
    report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=8,source_sha256=hashlib.sha256(pathlib.Path(__file__).with_name('main.py').read_bytes()).hexdigest(),real_models_data_labels_loaded=False,benefit_established=False,scope='Teacher heldTime perturbation exclusion, completecrossfit, activeprivilegedsofttargets, rawstudentwidth/Iron, fullprefix path, ownfitrebuild, queryinvariance, selected+learnedcoldpersistence.')
    pathlib.Path(__file__).with_name('SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
if __name__=='__main__':main()
