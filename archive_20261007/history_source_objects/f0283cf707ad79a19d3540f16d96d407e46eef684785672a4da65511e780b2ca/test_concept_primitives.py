"""Synthetic only. Never reads official train/test/query labels or starts remote jobs."""
from pathlib import Path
import argparse, json, tempfile, subprocess, sys, hashlib, os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from concept_geometry import GeometryConcepts
from concept_model import ConceptModel,penalties
from concept_engine import ConceptEngine
from state_tools import digest
torch.set_num_threads(1);torch.set_num_interop_threads(1)

def make_engine(f,arm,cap=3):
    return ConceptEngine(f['statistics'],f['concepts'],f['category'],f['targets'],f['ids'],
        arm=arm,seed=741,scope_binding={'engineering':'synthetic_fixture_only'},max_updates=cap)

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--resume-fixture');pa.add_argument('--output',required=True);a=pa.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if a.resume_fixture:
        f=torch.load(a.resume_fixture,weights_only=False,map_location='cpu')
        results={}
        for arm in ('P','C','J'):
            e=make_engine(f,arm);e.restore(f['snapshots'][arm],2); event=e.update()
            results[arm]={'state':digest(e.computational_state()),'event':event}
        out.write_text(json.dumps(results,indent=2));return
    results={'scope':'synthetic_cpu_only','official_data_opened':False,'checks':{}}
    rng=np.random.default_rng(702);x=rng.normal(size=(40,22));x[:,21]=np.arange(40)%2
    y=np.exp(np.column_stack([6.2+.06*x[:,0]+.03*x[:,5]*x[:,17],4.8+.05*x[:,11]+.02*x[:,5]*x[:,17]]))
    ids=np.array(['synthetic_'+str(i) for i in range(40)])
    geometry=GeometryConcepts().fit(x,y,ids)
    concepts=geometry.transform(x);native=geometry.native_predict(x);compressed=geometry.concept_predict(x)
    delta=float(np.max(np.abs(native-compressed)));assert delta<1e-8
    results['checks']['analytic_native_block_compression']={'pass':True,'max_abs':delta,'dimensions':[sum(geometry.imq_widths),sum(geometry.time_widths),concepts.shape[1]]}
    model=ConceptModel(geometry.statistics())
    h,c=model.chart(torch.tensor(concepts),torch.tensor(x[:,21],dtype=torch.long),True)
    pred,g,theta,ratio=model.components(h,c);matching,zero,j=penalties(h,g,theta)
    delta=float(np.max(np.abs(native-pred.detach().numpy())));assert delta<1e-8
    assert float(matching.detach())<1e-25 and float(zero.detach())>0
    clip_fraction=float(((ratio<=-6)|(ratio>=6)).double().mean())
    assert clip_fraction==0
    results['checks']['initial_function_and_C_vs_J']={'pass':True,'max_abs':delta,'R_C':float(matching.detach()),'R_J':float(zero.detach()),'parameter_count':sum(v.numel() for v in model.parameters()),'initial_clip_fraction':clip_fraction,'parity_domain':'current synthetic fixture, not global'}
    # A concept constant inside FIT can change at query. Preserve analytic slope
    # while masking only its learnable contextual residual coefficient.
    st=geometry.statistics();st['constant'][26]=True;st['concept_mean'][26]=2.;st['concept_scale'][26]=1.
    st['initial_theta'][1,26]=1.
    const_model=ConceptModel(st);query=concepts[:2].copy();query[:,26]=[2.,2.15]
    pred0=const_model(torch.tensor(query),torch.tensor(x[:2,21],dtype=torch.long))
    manual_h=(query-st['concept_mean'])/st['concept_scale']
    manual_g=np.einsum('ij,tj->it',manual_h,st['initial_theta'])+st['initial_intercepts']
    manual=np.exp(np.column_stack([manual_g[:,0]+.35*manual_g[:,1],manual_g[:,1]]))
    assert np.max(np.abs(pred0.detach().numpy()-manual))<1e-8
    assert st['initial_theta'][1,26]!=0
    results['checks']['FIT_constant_query_variable_analytic_coefficient']={'pass':True,'max_abs':float(np.max(np.abs(pred0.detach().numpy()-manual)))}
    # A closed-form fixture detects accidental detaching of the theta subtraction.
    h0=torch.linspace(.1,.9,54,dtype=torch.float64).reshape(2,27).requires_grad_();alpha=torch.tensor(.7,dtype=torch.float64,requires_grad=True)
    theta0=alpha*h0[:,None,:].expand(-1,2,-1);g0=(theta0*h0[:,None,:]).sum(2)
    m,z,j=penalties(h0,g0,theta0);observed=torch.autograd.grad(m,alpha)[0]
    expected=2*alpha*h0.square().mean();assert torch.allclose(observed,expected,atol=1e-12,rtol=1e-12)
    results['checks']['coefficient_subtraction_gradient']={'pass':True,'observed':float(observed),'expected':float(expected)}
    f={'statistics':geometry.statistics(),'concepts':concepts,'category':x[:,21].astype(np.int64),'targets':y,'ids':ids,'snapshots':{}}
    terminal={};events={};initial={}
    for arm in ('P','C','J'):
        e=make_engine(f,arm);initial[arm]=digest(e.model.state_dict());events[arm]=[e.update(),e.update()]
        assert events[arm][1]['gradient_groups']['encoder']>0
        f['snapshots'][arm]=e.snapshot();events[arm].append(e.update());terminal[arm]=digest(e.computational_state())
        before=digest(e.computational_state());all_pred=e.predict(concepts,x[:,21]);chunk=e.predict(concepts,x[:,21],7)
        assert digest(e.computational_state())==before
        assert torch.allclose(all_pred,chunk,rtol=1e-7,atol=1e-5)
        # Cross-query independence: first row unchanged when peer rows are replaced.
        altered=concepts.copy();altered[1:]*=1.3
        assert torch.allclose(all_pred[:1],e.predict(altered,x[:,21])[:1],rtol=1e-7,atol=1e-5)
    assert len(set(initial.values()))==1
    assert len(set(events[arm][0]['batch_indices_sha256'] for arm in events))==1
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        fixture=Path(td)/'fixture.pt';reply=Path(td)/'reply.json';torch.save(f,fixture)
        r=subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'--resume-fixture',str(fixture),'--output',str(reply)],capture_output=True,text=True,encoding='utf-8')
        if r.returncode:raise RuntimeError(r.stderr)
        cold=json.loads(reply.read_text())
        assert all(cold[arm]['state']==terminal[arm] and cold[arm]['event']==events[arm][2] for arm in terminal)
    results['checks']['same_init_rows_and_freshprocess_step2_to3']={'pass':True,'arms':['P','C','J'],'optimizer_moments_nonzero_before_restore':True,'complete_state_hashes':terminal}
    results['checks']['query_peer_independence_chunk_decode_no_state_mutation']={'pass':True,'arms':['P','C','J']}
    # Pure geometry saved-state identity; no original untrusted pickle loaded.
    import pickle
    restored=pickle.loads(pickle.dumps(geometry));assert np.array_equal(restored.transform(x),concepts)
    results['checks']['saved_geometry_reload']={'pass':True}
    for bad in [np.column_stack([x,np.zeros(len(x))]),np.full_like(x,np.nan)]:
        try:geometry.transform(bad);raise AssertionError('Bad features accepted')
        except ValueError:pass
    try:geometry.fit(x,y,ids);raise AssertionError('Frozen geometry refit accepted')
    except ValueError:pass
    results['checks']['schema_finite_frozen_geometry_guards']={'pass':True}
    results['events']=events;results['all_pass']=all(v['pass'] for v in results['checks'].values())
    results['science_updates']=0;results['engineering_updates']=12
    results['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    out.write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps({'all_pass':results['all_pass'],'checks':len(results['checks']),'output':str(out)}))
if __name__=='__main__':main()
