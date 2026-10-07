import json,pathlib,tempfile,hashlib
import main as m
from synthetic_fixture import entries
np=m.np;torch=m.torch
def main():
    rng=np.random.default_rng(7);x=rng.normal(size=(64,4));x[:,3]=np.arange(64)%3;names=['a','b','c','spout_no'];p=np.c_[np.full(64,500.),np.full(64,100.)];y=p.copy();y[:,1]+=x[:,0]
    with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as folder:
        folder=pathlib.Path(folder);warm=entries(folder/'selection',list(range(48)),names)
        for arm in ('nonlinear','tangent'):
            c=dict(arm=arm,width=16,max_epochs=3,patience=3,batch_size=16,warm_entries=warm,fit_idx=list(range(48)),query_idx=list(range(48,64)))
            selected=m.fit_predict(c,x[:48],y[:48],p[:48],x[48:],p[48:],names,7,selection_y=y[48:])
            assert selected['curves'][0]['fit_time_mae_min']==np.abs(p[:48,1]-y[:48,1]).mean()
            assert np.array_equal(selected['prediction'][:,0],p[48:,0])
            raw=torch.tensor(x[:4],dtype=torch.float64);dis=selected['model'].displacement(raw)
            assert torch.equal(dis[:,3],torch.zeros(4,dtype=torch.float64));assert (dis[:,:3].abs()<=.25*raw.new_tensor(selected['model'].prep.scale)+1e-12).all()
            assert all(not q.requires_grad for q in selected['model'].teacher.parameters())
            new={**c,'warm_entries':entries(folder/('refit_'+arm),list(range(56)),names),'fit_idx':list(range(56)),'query_idx':list(range(56,64))}
            final=m.fit_predict(new,x[:56],y[:56],p[:56],x[56:],p[56:],names,7,selected_settings=selected['selected_settings'])
            artifact=folder/(arm+'.pt');final['model'].save(artifact)
            assert np.array_equal(m.Model.load(artifact).predict(x[56:],p[56:]),final['prediction'])
            assert final['model'].teacher.states[0]['fit_idx_hash']!=selected['model'].teacher.states[0]['fit_idx_hash']
        # Full deformation differs from tangent at finite displacement and converges first order.
        model=selected['model'];model.c['arm']='nonlinear'
        with torch.no_grad():model.warp.head.bias.fill_(.4)
        full=model.correction(raw);model.c['arm']='tangent';linear=model.correction(raw)
        assert float((full-linear).abs().max())>1e-7
        with torch.no_grad():model.warp.head.bias.fill_(1e-5);model.warp.head.weight.zero_()
        model.c['arm']='nonlinear';full=model.correction(raw);model.c['arm']='tangent';linear=model.correction(raw)
        assert float((full-linear).abs().max())<1e-6
    out=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=8,real_data_models_labels_loaded=False,source_sha256=hashlib.sha256(pathlib.Path(__file__).with_name('main.py').read_bytes()).hexdigest(),benefit_established=False)
    pathlib.Path(__file__).with_name('SYNTHETIC_REPORT.json').write_text(json.dumps(out,indent=2)+'\n','utf-8');print(json.dumps(out))
if __name__=='__main__':main()
