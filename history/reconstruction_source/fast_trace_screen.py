"""Algebraically shared first-stage screening; final fits use the original routine."""
import runtime
from runtime import X, Y, load_base
from whitened_cubic import WhitenedCubicPursuit
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

_geometry = {}
_base_context = None


def geometry(layout):
    global _base_context
    if layout not in _geometry:
        if _base_context is None:
            base = load_base()
            residual = np.log(Y[:,1]/base.predict(X)[:,1]); residual -= residual.mean()
            _base_context = base, residual
        base, residual = _base_context
        probe=WhitenedCubicPursuit(layout=layout)
        probe.time=base.base.time; probe.iron=base.base.iron
        probe.scaler=StandardScaler().fit(probe.raw(X))
        z0=np.clip(probe.scaler.transform(probe.raw(X)),-3,3)
        values,vectors=np.linalg.eigh(z0.T@z0/len(z0))
        rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        z=z0@rotation; lower=np.c_[np.ones(len(X)),z]
        inverse=np.linalg.solve(lower.T@lower+.01*np.eye(lower.shape[1]),lower.T)
        projected_residual=residual-lower@(inverse@residual)
        _geometry[layout]=z,lower,inverse,residual,projected_residual,float(residual@residual)
    return _geometry[layout]


def first_stage(seed,layout,gtol=1e-5,normalize_starts=False):
    z,lower,inverse,residual,projected_residual,energy=geometry(layout)
    def objective(v):
        norm=np.linalg.norm(v);u=v/norm;t=z@u
        raw=t**3;g=raw-lower@(inverse@raw)
        num,den=residual@g,g@g
        # H is symmetric. H*Jacobian need not be formed for every coordinate.
        hg=g-lower@(inverse@g)
        grad=-2*num/den/energy*(z.T@(3*t*t*(projected_residual-num/den*hg)))
        return -num*num/(den*energy),(grad-u*(u@grad))/norm
    starts=np.random.default_rng(seed).normal(size=(3,z.shape[1]))
    if normalize_starts:
        starts /= np.linalg.norm(starts, axis=1)[:, None]
    fits=[minimize(objective,v,jac=True,method='L-BFGS-B',
                   options=dict(maxiter=25,ftol=1e-9,gtol=gtol)) for v in starts]
    fit=min(fits,key=lambda value:value.fun)
    return dict(training_direction_objective=float(fit.fun),iterations=int(fit.nit),success=bool(fit.success))
