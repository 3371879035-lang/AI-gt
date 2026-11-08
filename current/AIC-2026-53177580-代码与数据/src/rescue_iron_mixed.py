"""Frozen reconstruction implementation; numerical operations retained from the verified candidate."""
import math
import numpy as np
import mpmath as mp
from restored_curvature import RestoredCurvature
from rebuilt_modules import CORE


def evaluate(q,kind,mode):
    if mode=='numpy':return np.tanh(q) if kind=='tanh' else np.sin(q)
    if mode=='math':
        fun=math.tanh if kind=='tanh' else math.sin
        return np.array([fun(float(v)) for v in q])
    if mode=='correct':
        fun=mp.tanh if kind=='tanh' else mp.sin
        with mp.workdps(60):return np.array([float(fun(float(v))) for v in q])
    raise ValueError(mode)


def derivatives(ref,x,modes,argument='centered',order='separate'):
    z=ref.coords(x);h=.002;cols=[]
    for j,kind in enumerate(ref.kinds):
        w=np.exp(ref.p[2*j+1]);c=ref.p[2*j]
        if argument=='native':qm=w*(z[:,j]-c);qp=w*((z[:,j]+h)-c);qn=w*((z[:,j]-h)-c)
        elif argument=='centered':
            a=z[:,j]-c;qm=w*a;qp=w*(a+h);qn=w*(a-h)
        else:raise ValueError(argument)
        up=evaluate(qp,kind,modes[j])*ref.c[j+2]
        mid=evaluate(qm,kind,modes[j])*ref.c[j+2]
        down=evaluate(qn,kind,modes[j])*ref.c[j+2]
        local_order=order[j] if isinstance(order,(tuple,list)) else order
        if local_order=='left':num=up-2*mid+down
        elif local_order=='symmetric':num=up+down-2*mid
        else:num=(up-mid)+(down-mid)
        cols.append(num/(h*h))
    return np.column_stack(cols)


def matrices(core,d):
    high=np.column_stack([d[:,j]*core[:,k]*core[:,l] for j in range(5) for k in range(12) for l in range(k,12)])
    low=np.c_[np.ones(len(core)),core,d,(d[:,:,None]*core[:,None,:]).reshape(len(core),-1)]
    return np.asfortranarray(high),low


class MixedKernelCurvature(RestoredCurvature):
    def __init__(self,modes,argument='centered',order='separate'):
        self.modes=tuple(modes);self.argument=argument;self.order=order
    def raw(self,x):
        d=derivatives(self.reference,x,self.modes,self.argument,self.order)
        core=np.clip(self.input_scale.transform(x[CORE]),-4,4)
        return matrices(core,d)

