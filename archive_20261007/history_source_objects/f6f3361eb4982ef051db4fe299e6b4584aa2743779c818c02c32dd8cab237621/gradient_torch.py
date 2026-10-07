"""Two training VJPs compose shared gradients; this module never serves an aux.

Fit-local caller owns labels and resource admission. No external/model/data IO.
Author-inspired MetaBalance norm rule is an owned CPU adaptation in gradient_rule.
"""
import importlib.util,pathlib,torch
_spec=importlib.util.spec_from_file_location('_norm_ema_rule',pathlib.Path(__file__).with_name('gradient_rule.py'))
rule=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(rule)
SHARED=('encoder','key','label','transfer')


def compose_shared_gradients(net, main_loss, auxiliary_loss, state, active):
    named=list(net.named_parameters());parameters=[p for _,p in named]
    main=torch.autograd.grad(main_loss,parameters,retain_graph=True,allow_unused=True)
    aux=torch.autograd.grad(auxiliary_loss,parameters,retain_graph=False,allow_unused=True)
    norms={};gm=[];ga=[]
    for (name,p),m,a in zip(named,main,aux):
        if m is not None and not torch.isfinite(m).all():raise FloatingPointError('Main gradient')
        if a is not None and not torch.isfinite(a).all():raise FloatingPointError('Aux gradient')
        if name.split('.')[0] in SHARED:
            mv=torch.zeros_like(p) if m is None else m.detach()
            av=torch.zeros_like(p) if a is None else a.detach()
            norms[name]=(float(mv.norm()),float(av.norm()));gm.append(mv.flatten());ga.append(av.flatten())
    if not norms:raise ValueError('No shared representation parameters')
    proposed=rule.update_coefficients(state,norms)
    factors={name:(value if active else 1.) for name,value in proposed.items()}
    effective=[]
    for (name,p),m,a in zip(named,main,aux):
        if m is None and a is None:p.grad=None;continue
        mv=torch.zeros_like(p) if m is None else m.detach()
        av=torch.zeros_like(p) if a is None else a.detach()
        coefficient=factors.get(name,1.)
        # Head gradients are unchanged. The main gradient is never rescaled.
        value=mv+coefficient*av
        if not torch.isfinite(value).all():raise FloatingPointError('Composed gradient')
        p.grad=value
        if name.split('.')[0] in SHARED:effective.append((coefficient*av).flatten())
    gm=torch.cat(gm).to(torch.float64);ga=torch.cat(ga).to(torch.float64);ea=torch.cat(effective).to(torch.float64)
    nm=float(gm.norm());na=float(ga.norm());den=nm*na
    return dict(primary_shared_L2=nm,companion_shared_L2=na,effective_companion_shared_L2=float(ea.norm()),cosine=None if den==0 else float(torch.dot(gm,ga))/den,gradient_policy='metabalance' if active else 'raw_shared',auxiliary_factor_min=min(factors.values()),auxiliary_factor_max=max(factors.values()),auxiliary_factors=factors,training_vjps=2,extra_diagnostic_vjps=0)
