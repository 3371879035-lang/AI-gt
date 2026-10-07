"""Synthetic model algebra/gradient/extraction checks. No official data reads."""
from pathlib import Path
import copy
import hashlib
import json
import time
import torch
import nas_model as nm


def run():
    torch.set_num_threads(2)
    torch.manual_seed(391)
    x = torch.randn(40, 22)
    x[:, 21] = torch.arange(40) % 2
    y = torch.stack([150 + 8*x[:, 0] + 4*x[:, 1]*x[:, 2],
                     230 + 10*x[:, 3] - 6*x[:, 4]*x[:, 5]], -1)
    fit = {"raw22": x, "targets": y, "feature_names": ["f%d" % j for j in range(21)],
           "fit_units": torch.tensor([98765., 43210.])}
    config = {"seed": 742}
    checks = []
    details = {}
    def ok(name, value=True):
        if not bool(value):
            raise AssertionError(name)
        checks.append(name)
    rng = torch.get_rng_state().clone()
    m = nm.create_supernet(fit, config)
    ok("factory_preserves_CPU_RNG", torch.equal(rng, torch.get_rng_state()))
    ok("initial_function_is_own_A_target_mean", torch.allclose(m(x), y.mean(0).expand_as(y), atol=2e-5, rtol=1e-6))
    ok("own_A_units_ignore_packet_fullFIT_units", torch.equal(m.fit_units, y.abs().mean(0)))
    ok("parameter_partition", not ({id(p) for p in m.weight_parameters()} & {id(p) for p in m.arch_parameters()}) and len(m.arch_parameters()) == 1 and m.alpha.shape == (2, 210))
    ok("420_edge_shape", m.pair_outputs(x).shape == (40, 2, 210))
    loss = m.loss_terms(x, y)["loss"]
    ga = torch.autograd.grad(loss, m.alpha)[0]
    ok("zero_head_initial_alpha_gradient_zero", torch.equal(ga, torch.zeros_like(ga)))
    # No alpha gradient in ordinary training; buffers and alpha unchanged.
    wo = torch.optim.Adam(m.weight_parameters(), lr=.001)
    alpha0 = m.alpha.detach().clone()
    buffers0 = {k:v.clone() for k,v in m.named_buffers()}
    for _ in range(50):
        wo.zero_grad(set_to_none=True)
        m.loss_terms(x[:24], y[:24], detach_alpha=True)["loss"].backward()
        ok_value = m.alpha.grad is None
        if not ok_value:
            raise AssertionError("W_step_has_alpha_gradient")
        wo.step()
    ok("W_steps_preserve_alpha_and_all_buffers", torch.equal(alpha0,m.alpha) and all(torch.equal(v,buffers0[k]) for k,v in m.named_buffers()))
    ga = torch.autograd.grad(m.loss_terms(x[24:], y[24:])["loss"], m.alpha)[0]
    ok("real_alpha_sensitivity_after_weight_warmup", bool(torch.isfinite(ga).all()) and float(ga.norm()) > 1e-10)
    details["post_warmup_alpha_gradient_norm"] = float(ga.norm())
    weights0 = {k:v.clone() for k,v in m.named_parameters() if k!='alpha'}
    ao = torch.optim.Adam(m.arch_parameters(),lr=.0003,betas=(.5,.999))
    ao.zero_grad(set_to_none=True)
    m.alpha.grad = ga.detach().clone()
    ao.step()
    ok("alpha_step_preserves_W_and_buffers", all(torch.equal(v,weights0[k]) for k,v in m.named_parameters() if k!='alpha') and all(torch.equal(v,buffers0[k]) for k,v in m.named_buffers()))
    ok("alpha_actually_moves", not torch.equal(alpha0,m.alpha))
    # Double precision finite difference of a smooth output statistic, avoiding MAE kinks.
    md = copy.deepcopy(m).double()
    xd = x[24:].double()
    analytic = torch.autograd.grad(md(xd).sum(), md.alpha)[0]
    maximum_error = 0.
    for t,e in [(0,0),(0,209),(1,14),(1,150)]:
        v = float(md.alpha[t,e]); eps=1e-5
        with torch.no_grad(): md.alpha[t,e]=v+eps
        plus = float(md(xd).sum())
        with torch.no_grad(): md.alpha[t,e]=v-eps
        minus = float(md(xd).sum())
        with torch.no_grad(): md.alpha[t,e]=v
        fd=(plus-minus)/(2*eps)
        maximum_error=max(maximum_error,abs(fd-float(analytic[t,e])))
        if abs(fd-float(analytic[t,e]))>2e-6:
            raise AssertionError("alpha finite difference")
    details["alpha_finite_difference_max_abs_error"] = maximum_error
    ok("alpha_finite_difference")
    # Independent per-bank loop recovers vectorized pair evaluation.
    with torch.no_grad():
        z = (x[:3,:21]-m.fit_mean)/m.fit_scale
        loop=[]
        for bank in range(420):
            j,k=nm.PAIRS[bank%210]
            q=z[:,[j,k]]
            for layer,(w,bias) in enumerate(zip(m.pairs.weights,m.pairs.biases)):
                q=q@w[bank]+bias[bank]
                if layer<2:q=torch.relu(q)
            loop.append(q[:,0])
        loop=torch.stack(loop,1).reshape(3,2,210)
    ok("vectorized_pair_bank_matches_independent_loop",torch.allclose(loop,m.pair_outputs(x[:3]),atol=3e-7,rtol=1e-5))
    state_before={k:v.clone() for k,v in m.state_dict().items()}
    g = nm.extract_hard_graph(m,x[24:],y[24:],(1,3))
    maxdel=0.
    with torch.no_grad():
        for t in range(2):
            for e in range(210):
                pred = m.forward_without_edge(x[24:],t,e)
                r = ((pred[:,t]-y[24:,t]).abs()/m.fit_units[t]).mean()
                maxdel=max(maxdel,abs(float(r)-g['deletion_risk'][t][e]))
    ok("all420_cached_deletions_match_fresh_forward",maxdel<2e-7)
    details["deletion_max_abs_error"] = maxdel
    ok("extraction_preserves_entire_state",all(torch.equal(v,state_before[k]) for k,v in m.state_dict().items()))
    ok("hard_graph_quotas_unique",len(g['edges'])==4 and [sum(e['target']==t for e in g['edges']) for t in (0,1)]==[1,3] and len({(e['target'],e['pair_id']) for e in g['edges']})==4)
    # Tie case is deterministic lexicographic, records forced nonpositive edges.
    zero=nm.create_supernet(fit,config)
    gz=nm.extract_hard_graph(zero,x,y)
    ok("ties_and_nonpositive_are_explicit",[(e['target'],e['pair_id']) for e in gz['edges']]==[(0,0),(1,0),(1,1),(1,2)] and all(gz['selected_nonpositive']))
    h = nm.create_hard_model(fit,g,config)
    g2={'quota':[1,3],'edges':[{'target':t,'pair_id':e,'fields':list(nm.PAIRS[e])} for t,e in [(0,209),(1,207),(1,208),(1,209)]]}
    h2=nm.create_hard_model(fit,g2,config)
    ok("hard_only_four_slots_no_architecture",h.pairs.weights[0].shape[0]==4 and len(h.arch_parameters())==0 and not hasattr(h,'alpha') and sum(p.numel() for p in h.parameters())==4572)
    ok("graph_independent_shared_slot_initialization",all(torch.equal(v,dict(h2.named_parameters())[k]) for k,v in h.named_parameters()))
    ok("fresh_hard_function_same_across_graphs",torch.equal(h(x),h2(x)) and torch.allclose(h(x),y.mean(0).expand_as(y),atol=2e-5,rtol=1e-6))
    ok("fresh_hard_does_not_inherit_trained_supernet",not torch.equal(h.main.weights[-1],m.main.weights[-1]))
    h3=nm.create_hard_model(fit,g2,config,shared_initial_tensors=h.initial_tensors())
    ok("explicit_shared_slot_initialization",all(torch.equal(v,dict(h3.named_parameters())[k]) for k,v in h.named_parameters()))
    rejected=False
    try: nm.create_hard_model(fit,g,config,shared_initial_tensors=dict(m.named_parameters()))
    except ValueError: rejected=True
    ok("supernet_inheritance_rejected",rejected)
    bad=copy.deepcopy(g2);bad['edges'][1]['pair_id']=bad['edges'][2]['pair_id'];bad['edges'][1]['fields']=bad['edges'][2]['fields']
    rejected=False
    try: nm.create_hard_model(fit,bad,config)
    except ValueError: rejected=True
    ok("invalid_duplicate_graph_rejected",rejected)
    # Decoder reloading and immutable statistics use only source model state.
    recovered=nm.create_supernet(fit,config);recovered.load_state_dict(m.state_dict())
    ok("save_load_exact",torch.equal(m(x),recovered(x)))
    badx=x.clone();badx[0,21]=2
    rejected=False
    try:m(badx)
    except ValueError:rejected=True
    ok("category_encoding_guard",rejected)
    with torch.no_grad(): recovered.intercept.fill_(1000)
    rejected=False
    try:recovered(x)
    except FloatingPointError:rejected=True
    ok("unclipped_nonfinite_failclosed",rejected)
    return {'pass':True,'scope':'synthetic CPU algebra/gradients/model/extraction only; engine allRNG continuation and GPU audit separately required',
            'official_data_read':False,'tests':checks,'test_count':len(checks),'details':details,
            'supernet_parameters':sum(p.numel() for p in m.parameters()),'hard_parameters':sum(p.numel() for p in h.parameters())}

if __name__=='__main__':
    started=time.time()
    result=run()
    here=Path(__file__).resolve().parent
    result['elapsed_seconds']=time.time()-started
    result['source_sha256']=hashlib.sha256((here/'nas_model.py').read_bytes()).hexdigest()
    result['checks_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (here/'MODEL_CHECKS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
