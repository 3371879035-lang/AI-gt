"""Same convex head objective, high-precision refinement only on solver failure.

Float64 SPD Hessians propose Newton directions; 60-digit targets, gradients,
Armijo and iterate accumulation prevent tiny objective differences being lost.
Output is rounded to float64 and checked by the original 1e-8 stationarity gate.
"""
import numpy as np
import mpmath as mp
EVENTS=[]

def refine(d,target,initial,penalty,kind,delta):
    d=np.asarray(d,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    penalty=np.asarray(penalty,dtype=np.float64);initial=np.asarray(initial,dtype=np.float64)
    n,width=d.shape
    with mp.workdps(60):
        md=[[mp.mpf(float(v)) for v in row] for row in d]
        mt=[mp.mpf(float(v)) for v in target];pp=[mp.mpf(float(v)) for v in penalty]
        w=[mp.mpf(float(v)) for v in initial];dd=mp.mpf(float(delta));nn=mp.mpf(n)
        def evaluate(v,gradient=True):
            residual=[mp.fsum(a*b for a,b in zip(row,v))-t for row,t in zip(md,mt)]
            if kind=='mse':loss=[r*r/2 for r in residual];g=residual
            elif kind=='smooth_absolute':
                h=[mp.sqrt(r*r+dd*dd) for r in residual];loss=[r*r/(hi+dd) for r,hi in zip(residual,h)];g=[r/hi for r,hi in zip(residual,h)]
            else:raise ValueError(kind)
            obj=mp.fsum(loss)/nn+mp.fsum(p*a*a for p,a in zip(pp,v))/2
            grad=[mp.fsum(md[i][j]*g[i] for i in range(n))/nn+pp[j]*v[j] for j in range(width)] if gradient else None
            return obj,grad
        history=[]
        for iteration in range(60):
            old,grad=evaluate(w);station=max(abs(g) for g in grad)
            if station<=mp.mpf('1e-12'):break
            wf=np.asarray([float(a) for a in w]);r=d@wf-target
            if kind=='mse':h=np.ones(n)
            else:
                hh=np.hypot(r,delta);h=(delta/hh)**2/hh
            H=d.T@(h[:,None]*d)/n+np.diag(penalty)
            direction=np.linalg.solve(H,np.asarray([float(g) for g in grad]));mdirection=[mp.mpf(float(v)) for v in direction]
            descent=mp.fsum(g*v for g,v in zip(grad,mdirection))
            if descent<=0 or not np.isfinite(direction).all():raise FloatingPointError('High precision non-descent Newton direction')
            step=mp.mpf(1)
            for trial in range(70):
                candidate=[a-step*b for a,b in zip(w,mdirection)];value,_=evaluate(candidate,False)
                if value<=old-mp.mpf('0.0001')*step*descent:
                    w=candidate;history.append(dict(iteration=iteration+1,gradient_max=float(station),step=float(step),objective_before=float(old),objective_after=float(value)));break
                step/=2
            else:raise FloatingPointError('High precision Armijo failed')
        output=np.asarray([float(v) for v in w]);value,grad=evaluate([mp.mpf(float(v)) for v in output])
        high_station=float(max(abs(g) for g in grad))
        r=d@output-target
        g=r if kind=='mse' else r/np.hypot(r,delta)
        standard_station=float(np.max(np.abs(d.T@g/n+penalty*output)))
        if high_station>1e-10 or standard_station>1e-8:raise FloatingPointError('Refinement failed original stationarity gate: '+str((high_station,standard_station)))
        record=dict(precision_decimal_digits=60,iterations=iteration+1,high_precision_stationarity=high_station,
                           original_float64_stationarity=standard_station,objective=float(value),history=history,
                           original_threshold_unchanged=True,same_loss_delta_ridge=True,rows=n,head_dimension=width)
        EVENTS.append(record)
        return output,record
