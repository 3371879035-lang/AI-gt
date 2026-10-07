"""Necessary algebra/role/gradient/resume checks; synthetic rows only."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy,hashlib,json,pickle
from pathlib import Path
import numpy as np
import torch
from model import Net,Preprocessor,rnc_loss,literal_kernel,kernel_weights,kernel_diagnostics,id_allowed_mask,state_hash

def brute_rnc(features,targets):
    sim=-torch.linalg.vector_norm(features[:,None]-features[None,:],dim=-1)/2.
    dist=(targets[:,None]-targets[None,:]).abs().sum(-1)
    terms=[]
    for i in range(len(features)):
        for j in range(len(features)):
            if i!=j:
                allowed=(dist[i]>=dist[i,j]);allowed[i]=False
                terms.append(torch.logsumexp(sim[i,allowed],0)-sim[i,j])
    return torch.stack(terms).mean()

def tree_exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(tree_exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(tree_exact(x,y) for x,y in zip(a,b))
    return a==b

def main():
    torch.set_num_threads(1);torch.manual_seed(130);rng=np.random.default_rng(131);checks=[]
    def check(name,func):
        detail=func();checks.append(dict(name=name,passed=True,detail=detail or {}))
    def reference():
        x=torch.randn(9,5,dtype=torch.double,requires_grad=True);y=torch.randn(9,2,dtype=torch.double)
        a=rnc_loss(x,y);b=brute_rnc(x,y)
        ga=torch.autograd.grad(a,x,retain_graph=True)[0];gb=torch.autograd.grad(b,x)[0]
        torch.testing.assert_close(a,b,rtol=1e-13,atol=1e-13);torch.testing.assert_close(ga,gb,rtol=1e-12,atol=1e-12)
        return dict(loss=float(a.detach()),loss_max_error=float((a-b).abs().detach()),gradient_max_error=float((ga-gb).abs().max()))
    check('RNC_distinct_singleview_author_equation_value_and_gradient',reference)
    def ties():
        x=torch.randn(8,5,dtype=torch.double,requires_grad=True);y=torch.tensor([0,0,1,1,2,2,3,3],dtype=torch.double)[:,None]
        a=rnc_loss(x,y);b=brute_rnc(x,y);ga=torch.autograd.grad(a,x,retain_graph=True)[0];gb=torch.autograd.grad(b,x)[0]
        torch.testing.assert_close(a,b,rtol=1e-13,atol=1e-13);torch.testing.assert_close(ga,gb,rtol=1e-12,atol=1e-12)
        return dict(ties_use_greater_equal=True,positive_in_denominator=True,self_excluded=True)
    check('RNC_tie_group_denominators_and_gradient',ties)
    def collapsed():
        for y in (torch.ones(7,1),torch.arange(7.)[:,None]):
            x=torch.zeros(7,5,requires_grad=True);loss=rnc_loss(x,y);grad=torch.autograd.grad(loss,x)[0]
            assert torch.isfinite(loss) and torch.isfinite(grad).all()
        x=torch.randn(7,5);a=rnc_loss(x,torch.ones(7,1));b=brute_rnc(x,torch.ones(7,1))
        torch.testing.assert_close(a,b)
        return dict(norm_zero_subgradient_finite=True,collapsed_representation_can_be_stationary=True,
            loss_finite_is_not_proof_of_representation_learning=True)
    check('RNC_constant_targets_and_collapsed_features_finite',collapsed)
    def invariance():
        x=torch.randn(9,5,dtype=torch.double);y=torch.tensor([0.,0.,1.,2.,2.,4.,4.,6.,9.],dtype=torch.double)[:,None]
        torch.testing.assert_close(rnc_loss(x,y),rnc_loss(x,y+37.),rtol=1e-13,atol=1e-13)
        p=torch.tensor([4,1,7,3,8,0,6,2,5]);torch.testing.assert_close(rnc_loss(x,y),rnc_loss(x[p],y[p]),rtol=1e-13,atol=1e-13)
        return dict(target_common_shift_and_row_permutation_invariant=True)
    check('RNC_target_shift_and_permutation',invariance)
    q=torch.randn(3,6,dtype=torch.double,requires_grad=True);s=torch.randn(11,6,dtype=torch.double,requires_grad=True)
    values=torch.randn(11,2,dtype=torch.double,requires_grad=True)
    def literal():
        p,w=literal_kernel(q,s,values);g=torch.autograd.grad(p[1,0],values,retain_graph=True)[0]
        torch.testing.assert_close(g[:,0],w[1],rtol=0,atol=0);assert torch.equal(g[:,1],torch.zeros_like(g[:,1]))
        assert (w>=0).all();torch.testing.assert_close(w.sum(1),torch.ones(3,dtype=torch.double),rtol=0,atol=1e-15)
        assert ((p>=values.min(0).values)&(p<=values.max(0).values)).all()
        return dict(value_Jacobian_exact_weights=True,convex_hull=True,nonnegative_mass=True)
    check('Literal_support_value_Jacobian_mass_convex_hull',literal)
    def shift():
        p,w=literal_kernel(q,s,values);shifted,_=literal_kernel(q,s,values+3.75)
        torch.testing.assert_close(shifted,p+3.75,rtol=0,atol=2e-15)
        changed=values.detach().clone();changed[0,0]+=1.;p2,_=literal_kernel(q,s,changed)
        torch.testing.assert_close(p2[:,0]-p[:,0],w[:,0],rtol=1e-12,atol=1e-15)
        return dict(label_common_shift_equivariant=True,individual_value_changes_weighted_output=True,
            influence_can_be_tiny_without_weight_lower_bound=True)
    check('Literal_label_shift_and_individual_content',shift)
    def roles():
        qi=np.array([11,13]);si=np.array([11,12,13,14]);a=id_allowed_mask(qi,si,qi)
        assert torch.equal(a,torch.tensor([[False,True,False,True],[False,True,False,True]]))
        p,w=literal_kernel(torch.ones(2,6),torch.ones(4,6),torch.arange(4.)[:,None],mask=a)
        assert torch.equal(w[:,[0,2]],torch.zeros_like(w[:,[0,2]]));assert (p==2).all()
        for fun in (lambda:id_allowed_mask([11],[11]),lambda:kernel_weights(torch.ones(1,2),torch.ones(2,2),mask=torch.zeros(1,2,dtype=torch.bool))):
            try:fun();raise AssertionError('Expected role failure')
            except ValueError:pass
        return dict(actual_self_ID_and_wholechunk_excluded=True,empty_support_failclosed=True)
    check('Self_actual_ID_wholequerychunk_and_empty_support',roles)
    raw=rng.normal(size=(37,24));raw[:,21]=rng.integers(1,3,37);raw[:,22:]=np.nan
    pre=Preprocessor().fit(raw);z,cat=pre.transform(raw);net=Net(len(pre.categories),2)
    def features():
        before=pre.digest();changed=raw.copy();changed[:,22:]=1e8;z2,c2=pre.transform(changed)
        assert torch.equal(z,z2) and torch.equal(cat,c2) and pre.digest()==before
        unknown=raw[:2].copy();unknown[:,21]=7.;_,cu=pre.transform(unknown);assert (cu[:,-1]==1).all()
        assert not any(('label' in k or 'head' in k or 'icl' in k or 'decoder' in k or 'columns' in k) for k in net.state_dict())
        return dict(raw22_only=True,parent_NaN_ignored=True,FIT_statistics_fixed=True,unknown_category=True,
            no_label_MLP_ICL_head_reconstruction_or_unused_modules=True)
    check('FIT_only_feature_normalization_and_active_allocation',features)
    def group():
        net.eval();k=net.encode(z,cat);parts=torch.cat([net.encode(z[:13],cat[:13]),net.encode(z[13:],cat[13:])])
        torch.testing.assert_close(k,parts,rtol=1e-7,atol=1e-5)
        p,_=literal_kernel(k[:6],k[8:],torch.randn(29,2));pp,_=literal_kernel(parts[:6],parts[8:],torch.randn(29,2))
        # Use the SAME values for output grouping (the different values above are not compared).
        vv=torch.randn(29,2);allp,_=literal_kernel(k[:6],k[8:],vv)
        splitp=torch.cat([literal_kernel(k[:2],k[8:],vv)[0],literal_kernel(k[2:6],k[8:],vv)[0]])
        assert torch.equal(allp,splitp)
        return dict(encoded_keys_group_tolerance_relative=1e-7,encoded_keys_group_tolerance_absolute=1e-5,
            fixedkey_literal_kernel_group_exact=True)
    check('Query_group_invariance_without_query_statistics',group)
    def net_forward():
        values=torch.randn(29,2)
        a,diag=net(z[:8],cat[:8],z[8:],cat[8:],values)
        kk=net.encode(z,cat);b,_=literal_kernel(kk[:8],kk[8:],values)
        assert torch.equal(a,b)
        json.dumps(diag)
        assert diag['support_labels_enter_output_as_literal_values'] and diag['temperature']==2.
        return dict(fullnetwork_forward_literal_algebra_exact=True,diagnostic_JSONsafe=True)
    check('Actual_Net_forward_and_diagnostic_contract',net_forward)
    def failclosed():
        for fun in (lambda:rnc_loss(torch.ones(1,3),torch.ones(1,1)),
                    lambda:rnc_loss(torch.ones(3,3),torch.ones(3,1),T=1),
                    lambda:kernel_weights(torch.empty(0,3),torch.ones(3,3)),
                    lambda:kernel_weights(torch.ones(2,3),torch.ones(3,3),T=1)):
            try:fun();raise AssertionError('Expected fixed graph/shape failure')
            except ValueError:pass
        return dict(fixed_temperature_and_empty_input_failclosed=True)
    check('Fixed_temperature_and_empty_shapes_failclosed',failclosed)
    def gradients():
        n=Net(len(pre.categories),2);keys=n.encode(z[:24],cat[:24]);t=torch.randn(24,2)
        loss=rnc_loss(keys,t);a=torch.autograd.grad(loss,n.numeric.weight,retain_graph=True)[0]
        p,w=literal_kernel(keys[:8],keys[8:],t[8:]);b=torch.autograd.grad((p-t[:8]).abs().mean(),n.numeric.weight)[0]
        assert torch.isfinite(a).all() and torch.isfinite(b).all() and float(a.norm())>0 and float(b.norm())>0
        return dict(RNC_feature_gradient_norm=float(a.norm()),literal_MAE_feature_gradient_norm=float(b.norm()))
    check('Both_risks_reach_actual_feature_Transformer',gradients)
    def saved():
        x=pickle.loads(pickle.dumps(net,protocol=5));assert state_hash(net.state_dict())==state_hash(x.state_dict())
        assert torch.equal(net.encode(z,cat),x.encode(z,cat))
        return dict(samebatch_saved_feature_forward_exact=True)
    check('Save_load_actual_network_forward_exact',saved)
    def resume(risk):
        def initialize():
            torch.manual_seed(313);n=Net(len(pre.categories),2);o=torch.optim.AdamW(n.parameters(),lr=.001,weight_decay=.0001)
            return n,o,np.random.default_rng(317),[]
        target=torch.tensor(rng.normal(size=(37,2)),dtype=torch.float32)
        def run(n,o,g,history,a,b):
            for step in range(a+1,b+1):
                ix=g.permutation(37)[:24];keys=n.encode(z[ix],cat[ix]);y=target[ix]
                pred,weights=literal_kernel(keys[:8],keys[8:],y[8:]);mae=(pred-y[:8]).abs().mean()
                loss=mae if risk=='literal_MAE' else rnc_loss(keys,y)
                o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),2.);o.step()
                history.append(dict(step=step,loss=float(loss.detach()),diagnostic_MAE=float(mae.detach()),state=state_hash(n.state_dict())))
            return n,o,g,history
        n,o,g,h=initialize();run(n,o,g,h,0,4)
        full=dict(model=n.state_dict(),optimizer=o.state_dict(),numpy_rng=copy.deepcopy(g.bit_generator.state),torch_rng=torch.get_rng_state(),history=h)
        n1,o1,g1,h1=initialize();run(n1,o1,g1,h1,0,2)
        checkpoint=pickle.loads(pickle.dumps(dict(model=n1.state_dict(),optimizer=o1.state_dict(),numpy_rng=copy.deepcopy(g1.bit_generator.state),torch_rng=torch.get_rng_state(),history=h1),protocol=5))
        n2,o2,g2,h2=initialize();n2.load_state_dict(checkpoint['model']);o2.load_state_dict(checkpoint['optimizer']);g2.bit_generator.state=checkpoint['numpy_rng'];torch.set_rng_state(checkpoint['torch_rng']);h2=checkpoint['history']
        run(n2,o2,g2,h2,2,4)
        split=dict(model=n2.state_dict(),optimizer=o2.state_dict(),numpy_rng=copy.deepcopy(g2.bit_generator.state),torch_rng=torch.get_rng_state(),history=h2)
        assert tree_exact(full,split)
        assert torch.equal(n.encode(z,cat),n2.encode(z,cat))
        return dict(risk=risk,full4_vs2_plus_resume2_model_AdamW_moments_NumPy_Torch_RNG_curves_prediction_exact=True,
            synthetic_optimizer_steps_per_chain=4,official_FIT_opened=False)
    check('Literal_MAE_real_AdamW_RNG_exact_split_resume',lambda:resume('literal_MAE'))
    check('RNC_real_AdamW_RNG_exact_split_resume',lambda:resume('RNC'))
    report=dict(schema='rank_geometry_math_source_tiny_checks_v1',model_source_sha256=hashlib.sha256((Path(__file__).parent/'model.py').read_bytes()).hexdigest(),
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),passed=True,math_checks=checks,
        official_FIT_opened=False,query_truth_opened=False,outer_truth_opened=False,original689_opened=False,
        long_training_started=False,no_effectiveness_claim=True)
    (Path(__file__).parent/'TESTS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=True,checks=len(checks),model_sha=report['model_source_sha256'])))

if __name__=='__main__':main()
