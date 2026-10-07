"""Two-pass parameter-neighborhood objective with exact restoration.

An architecture-only SAM-inspired training step, using only the current fit
minibatch. It never receives selection labels, query labels, or a model API.
"""
import torch

def sharpness_step(parameters, optimizer, closure, radius):
    parameters=[p for p in parameters if p.requires_grad]
    if not 0<=float(radius)<1: raise ValueError('Invalid perturbation radius')
    rng=torch.get_rng_state();optimizer.zero_grad(set_to_none=True)
    first=closure()
    if not torch.isfinite(first): raise FloatingPointError('Nonfinite base objective')
    first.backward()
    gradients=[p.grad for p in parameters if p.grad is not None]
    norm=torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])) if gradients else torch.tensor(0.)
    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient norm')
    if float(norm)==0 or radius==0:
        torch.nn.utils.clip_grad_norm_(parameters,5.)
        optimizer.step();return dict(base_loss=float(first.detach()),sharp_loss=float(first.detach()),gradient_norm=float(norm))
    originals=[p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            for p in parameters:
                if p.grad is not None: p.add_(p.grad*(radius/(norm+1e-12)))
        # Common random numbers isolate weight perturbation from dropout noise.
        torch.set_rng_state(rng);optimizer.zero_grad(set_to_none=True);second=closure()
        if not torch.isfinite(second): raise FloatingPointError('Nonfinite perturbed objective')
        second.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError('Nonfinite sharp gradient')
    finally:
        with torch.no_grad():
            for p,original in zip(parameters,originals): p.copy_(original)
    torch.nn.utils.clip_grad_norm_(parameters,5.);optimizer.step()
    return dict(base_loss=float(first.detach()),sharp_loss=float(second.detach()),gradient_norm=float(norm))
