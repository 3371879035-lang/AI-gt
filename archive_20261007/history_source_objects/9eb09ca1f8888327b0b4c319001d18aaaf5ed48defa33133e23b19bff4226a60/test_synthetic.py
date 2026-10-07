import hashlib,json,pathlib,tempfile
import main as m
np=m.np
def main():
    rng=np.random.default_rng(72);x=rng.normal(size=(160,5));x[:,4]=np.arange(160)%3;names=['a','b','c','d','spout_no'];p=np.c_[np.full(160,500.),np.full(160,100.)]
    y=p.copy();y[:,0]+=15*x[:,2]+10*x[:,0];y[:,1]+=8*np.tanh(x[:,0])+4*x[:,1]
    outputs={}
    for arm in ('cascade','zero_features'):
        selected=m.fit_predict({'arm':arm},x[:128],y[:128],p[:128],x[128:],p[128:],names,7,selection_y=y[128:]);outputs[arm]=selected
        assert selected['selected_settings']['epochs']>0;assert np.array_equal(selected['prediction'][:,0],p[128:,0])
        assert all(v['minimum']>0 for trace in selected['diagnostics']['layer_trace'] for v in trace['oob_tree_counts'])
        assert all(trace['forest_tree_counts']==[64,64] for trace in selected['diagnostics']['layer_trace'])
        final=m.fit_predict({'arm':arm},x[:144],y[:144],p[:144],x[144:],p[144:],names,7,selected_settings=selected['selected_settings'])
        assert final['diagnostics']['fit_rows']==144 and len(final['model'].layers)==selected['selected_settings']['epochs']
        assert final['model'].prep.center.tolist()!=selected['model'].prep.center.tolist()
        assert np.allclose(final['model'].predict(x[144:145],p[144:145]),final['prediction'][:1],atol=1e-12,rtol=0)
        with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as directory:
            artifact=pathlib.Path(directory)/'model.pkl';final['model'].save(artifact);assert np.array_equal(m.Model.load(artifact).predict(x[144:],p[144:]),final['prediction'])
    assert outputs['cascade']['curves'][1]==outputs['zero_features']['curves'][1]
    assert outputs['cascade']['diagnostics']['layer_trace'][1]['augmentation_std']!=[0.]*4
    model=outputs['cascade']['model'];forest=model.layers[0][0];features=np.c_[model.prep.transform(x[:128]),np.zeros((128,4))]
    manual=np.zeros(2);count=0
    for tree,samples in zip(forest.estimators_,forest.estimators_samples_):
        if 0 not in samples:manual+=tree.predict(features[:1])[0];count+=1
    assert count>0 and np.allclose(manual/count,forest.oob_prediction_[0],atol=1e-12,rtol=0)
    report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=8,source_sha256=hashlib.sha256(pathlib.Path(__file__).with_name('main.py').read_bytes()).hexdigest(),real_models_data_labels_loaded=False,benefit_established=False,scope='Eight groups: origin/control, jointfeatures/directOOB, nativecount, Iron, ownfit rebuild, query invariance, persistence, active cascade coordinates. Not full-pipeline OOF claim.')
    pathlib.Path(__file__).with_name('SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
if __name__=='__main__':main()
