import hashlib,json,pathlib,tempfile
import main as m
np=m.np
def main():
    rng=np.random.default_rng(17);x=rng.normal(size=(192,22));x[:,21]=np.arange(192)%3;names=['n'+str(i) for i in range(21)]+['spout_no']
    p=np.c_[np.full(192,500.),np.full(192,100.)];y=p.copy();y[:,1]+=3*x[:,0]+np.where(x[:,0]>0,2*x[:,1],2*x[:,2])
    for arm in ('agop_split','pca_split'):
        selected=m.fit_predict({'arm':arm},x[:160],y[:160],p[:160],x[160:],p[160:],names,7,selection_y=y[160:])
        assert np.array_equal(selected['prediction'][:,0],p[160:,0]);assert selected['curves'][0]['selection_time_mae_min']==np.abs(p[160:,1]-y[160:,1]).mean()
        final=m.fit_predict({'arm':arm},x[:176],y[:176],p[:176],x[176:],p[176:],names,7,selected_settings=selected['selected_settings'])
        assert final['diagnostics']['fit_rows']==176;assert sum(final['diagnostics']['leaf_rows'])==176
        assert len(final['curves'])==selected['selected_settings']['epochs']+1
        for leaf in m.leaves(final['model'].tree):assert np.linalg.eigvalsh(leaf['M']).min()>-1e-8
        q=final['model'].predict(x[176:177],p[176:177]);qq=final['model'].predict(x[176:],p[176:]);assert np.allclose(q,qq[:1],rtol=0,atol=1e-10)
        with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as directory:
            artifact=pathlib.Path(directory)/'model.pt';final['model'].save(artifact);assert np.array_equal(m.Model.load(artifact).predict(x[176:],p[176:]),final['prediction'])
    z=m.k.FitEncoding(x,names).transform(x);trace=[];tree=m.build(z,y[:,1],np.arange(len(x)),2,'agop_split',None,trace)
    rows=np.concatenate([v['rows'] for v in m.leaves(tree)]);assert np.array_equal(np.sort(rows),np.arange(len(x)))
    pca=m.build(z,y[:,1],np.arange(len(x)),2,'pca_split',None,[]);pca2=m.build(z,y[::-1,1],np.arange(len(x)),2,'pca_split',None,[])
    assert np.array_equal(pca['vector'],pca2['vector'])
    agop2=m.build(z,y[::-1,1],np.arange(len(x)),2,'agop_split',None,[]);assert not np.allclose(tree['vector'],agop2['vector'])
    report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=8,source_sha256=hashlib.sha256(pathlib.Path(__file__).with_name('main.py').read_bytes()).hexdigest(),real_models_data_labels_loaded=False,benefit_established=False)
    pathlib.Path(__file__).with_name('SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
if __name__=='__main__':main()
