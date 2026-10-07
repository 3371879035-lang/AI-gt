"""Synthetic mechanism/serialization checks. No fit_predict or optimizer call."""
import ast
import hashlib
import json
import importlib.util
from pathlib import Path
import tempfile
import numpy as np
import torch
from history_models import FitTransform, OrthogonalFeatures, SurfaceNet, MetricLocalNet, HistoryModel, DEFAULTS

ROOT=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']

def run():
    torch.set_num_threads(1);torch.manual_seed(417);rng=np.random.default_rng(417)
    x=rng.normal(size=(320,22));x[:,-1]=rng.integers(0,3,len(x));query=x[10:25].copy()
    passed=[]
    f=OrthogonalFeatures(x,NAMES,True);a,b=f.transform(x)
    cross=np.c_[np.ones(len(a)),a].T@b/len(a)
    assert np.max(abs(cross))<1e-4
    passed.append('pair_basis_empirically_orthogonal_to_all_fit_marginals')
    ref=f.transform(query);center=f.prep.center.copy();scale=f.scale.copy()
    weird=query.copy();weird[0,:21]=1e7;f.transform(weird)
    assert np.array_equal(center,f.prep.center) and np.array_equal(scale,f.scale)
    assert all(np.array_equal(v,w) for v,w in zip(ref,f.transform(query)))
    passed.append('query_transform_does_not_update_fit_buffers')
    c={**DEFAULTS,'line':'surface','surface_arm':'orthogonal_gate'};n=SurfaceNet(f,c)
    with torch.no_grad():n.main[f.groups[0]]=0
    for i,(left,right) in enumerate(n.pairs):
        if left==0 or right==0:assert torch.equal(n.gates()[i],torch.zeros(2))
    loss=n(torch.from_numpy(a[:16]),torch.from_numpy(b[:16])).square().mean();loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in n.parameters())
    passed.append('zero_main_field_blocks_incident_pair_surface_and_finite_gradients')
    m=FitTransform(x,NAMES);z=torch.from_numpy(m.transform(x[:48]));my=torch.randn(48,2)
    mc={**DEFAULTS,'line':'metric_local','metric_arm':'learned_affine'};local=MetricLocalNet(m.width,mc)
    exclude=torch.arange(48)[None,:]==torch.arange(12)[:,None]
    p,trace=local(z[:12],z,my,exclude)
    changed=my.clone();changed[0]+=1000
    q,_=local(z[:1],z,changed,exclude[:1])
    assert torch.equal(q[0],p[0]) or torch.allclose(q[0],p[0],atol=1e-6,rtol=1e-6)
    passed.append('own_memory_label_is_excluded_from_local_ridge_prediction')
    p.square().mean().backward()
    assert local.embedding.weight.grad.abs().sum()>0 and local.log_scale.grad.abs().sum()>0
    assert torch.isfinite(local.embedding.weight.grad).all()
    passed.append('target_gradient_reaches_metric_through_affine_ridge_solve')
    cc={**mc,'metric_arm':'learned_constant'};const=MetricLocalNet(m.width,cc);const.load_state_dict(local.state_dict())
    constant,_=const(z[:12],z,my,exclude)
    assert not torch.allclose(p,constant,atol=1e-5,rtol=1e-5)
    passed.append('affine_readout_changes_prediction_at_identical_metric')
    for config,features,net,memory,labels in [(c,f,n,None,None),(mc,m,local,m.transform(x),rng.normal(size=(len(x),2)).astype('float32'))]:
        model=HistoryModel(net,config,features,np.array([6.,4.]),np.array([.12,.15]),memory,labels)
        pred=model.predict(query)
        # Temporary files remain under this isolated line directory.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path=Path(tmp)/'model.pt';model.save(path);restored=HistoryModel.load(path)
            assert np.array_equal(pred,restored.predict(query))
            assert np.array_equal(pred,restored.predict(query,np.full_like(pred,np.nan)))
        assert np.isfinite(pred).all() and (pred>0).all()
        passed.append(config['line']+'_bitwise_save_load_and_parent_independence')
    src=(ROOT/'history_models.py').read_text('utf-8');tree=ast.parse(src)
    fn=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='fit_predict')
    assert 'query_y' not in [a.arg for a in fn.args.args]
    assert "Positive frozen epoch required; no identity epoch0" in src
    passed.append('outer_query_label_argument_absent_and_epoch0_rejected')
    spec=importlib.util.spec_from_file_location('isolated_structural_model',ROOT/'history_models.py')
    isolated=importlib.util.module_from_spec(spec);spec.loader.exec_module(isolated)
    isolated_features=isolated.OrthogonalFeatures(x,NAMES,True)
    isolated_net=isolated.SurfaceNet(isolated_features,c)
    isolated_model=isolated.HistoryModel(isolated_net,c,isolated_features,np.array([6.,4.]),np.array([.12,.15]))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)/'isolated.pt';isolated_model.save(path)
        assert np.array_equal(isolated_model.predict(query),isolated.HistoryModel.load(path).predict(query))
    passed.append('worker_dynamic_import_unregistered_module_serializes_without_custom_pickle_classes')
    result=dict(status='PASS',checks=passed,checks_count=len(passed),
      synthetic_only=True,no_optimizer_or_training_called=True,
      source_sha256=hashlib.sha256((ROOT/'history_models.py').read_bytes()).hexdigest(),
      empirical_orthogonality_max_cross=float(np.max(abs(cross))),
      gradient_embedding_L1=float(local.embedding.weight.grad.abs().sum()))
    (ROOT/'MECHANISM_TEST_REPORT.json').write_text(json.dumps(result,indent=2)+'\n','utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
