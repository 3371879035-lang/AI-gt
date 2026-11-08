"""Frozen reconstruction implementation; numerical operations retained from the verified candidate."""
from copy import deepcopy
from itertools import product
import numpy as np
from scipy.special import erf,logsumexp
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler


TIME=['hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp','coal_rate','all_quality']


CORE=['spout_no','air_volume','oxygen','pig','consumption','fuel_rate','hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp','coal_rate','all_quality']


def fields(ref,x,order=0):
    z=ref.coords(x);n=len(ref.kinds);parts=[]
    for j,kind in enumerate(ref.kinds):
        q=np.exp(ref.p[2*j+1])*(z[:,j]-ref.p[2*j])
        if kind=='tanh':
            t=np.tanh(q);values=[t,1-t*t,-2*t*(1-t*t)]
        elif kind=='erf':
            d=2/np.sqrt(np.pi)*np.exp(-q*q);values=[erf(q),d,-2*q*d]
        elif kind=='atan':values=[np.arctan(q),1/(1+q*q),-2*q/(1+q*q)**2]
        elif kind=='sin':values=[np.sin(q),np.cos(q),-np.sin(q)]
        elif kind=='relu':values=[np.maximum(q,0),(q>0).astype(float),np.exp(-q*q/.02)]
        else:raise ValueError(kind)
        parts.append(values[order])
    if ref.target=='time':
        q=np.exp(ref.p[2*n])*(z[:,n]-ref.p[2*n+1])*(z[:,n+1]-ref.p[2*n+2])+ref.p[2*n+3]
        t=np.tanh(q);parts.append([t,1-t*t,-2*t*(1-t*t)][order])
    return np.column_stack(parts)


class GroupedLattice:
    def __init__(self,width_step=.2,pair_step=.2):self.width_step,self.pair_step=width_step,pair_step
    def design(self,x,width,pair):
        z=(x[TIME].to_numpy()-self.location)/self.scale
        return np.c_[(x.spout_no.to_numpy()==2).astype(float),erf(width*z[:,0]),3*np.tanh(width*z[:,1])+np.maximum(z[:,2],0),np.arctan(width*z[:,3]),np.tanh(pair*z[:,4]*z[:,5])]
    def fit(self,x,y,context,reference):
        raw=context[TIME].to_numpy();self.scale=raw.std(0);n=len(reference.features)
        centers=np.r_[reference.p[:2*n:2],reference.p[2*n+1:2*n+3]]
        self.location=.5*(np.median(raw,0)+reference.mean+reference.std*centers)
        native=np.exp(reference.p[1:2*n:2])*self.scale[:n]/reference.std[:n]
        self.width=float(np.round(np.median(native[[0,1,3]])/.2)*.2)
        self.pair=float(np.round(np.exp(reference.p[2*n])*np.prod(self.scale[-2:]/reference.std[-2:])/.2)*.2)
        target=np.log(y[:,1]);mean=target.mean();r=target-mean
        center=self.design(x,self.width,self.pair);center-=center.mean(0)
        residual=r-center@np.linalg.lstsq(center,r,rcond=None)[0]
        noise=float(residual@residual/(len(x)-6))
        neighbor=.005*np.array(list(product([-1,0,1],repeat=5)))
        states=[];costs=[]
        for width,pair in product(self.width+self.width_step*np.array([-1,0,1]),self.pair+self.pair_step*np.array([-1,0,1])):
            a=self.design(x,width,pair);am=a.mean(0);a=a-am;gram=a.T@a;rhs=a.T@r
            continuous=np.linalg.solve(gram,rhs);co=np.round(continuous/.005)*.005+neighbor
            costs.append(r@r-2*co@rhs+np.einsum('bi,ij,bj->b',co,gram,co));states.append((width,pair,am,co))
        costs=np.array(costs);lw=-(costs-costs.min())/(2*noise*2.)
        weights=np.exp(lw-logsumexp(lw));self.components=[]
        for k,(width,pair,am,co) in enumerate(states):
            mass=weights[k].sum();coef=weights[k]@co
            self.components.append((width,pair,mass*mean-am@coef,coef))
        self.diagnostics=dict(states=costs.size,width_structures=9,amplitude_groups=5,estimated_noise_variance=noise,minimum_sse=float(costs.min()),context_rows=len(context),width_center=self.width,pair_center=self.pair,width_step=self.width_step,pair_step=self.pair_step)
        return self
    def predict(self,x):return sum(intercept+self.design(x,width,pair)@coef for width,pair,intercept,coef in self.components)


class CubicPursuit:
    def __init__(self,seed=1701,layout='time_first',direction_alpha=1000.,ftol=1e-9,gtol=1e-5,normalize_starts=False,reuse_starts=False,method='L-BFGS-B',legacy_rng=False,normalize_objective=True,spout_encoding='binary',maxiter=25,jacobian='analytic',initial_scale=1.,initial_distribution='normal',rng_schedule='sequential'):
        self.seed,self.layout,self.direction_alpha,self.ftol,self.gtol=seed,layout,direction_alpha,ftol,gtol
        self.normalize_starts,self.reuse_starts,self.method=normalize_starts,reuse_starts,method
        self.legacy_rng=legacy_rng
        self.normalize_objective=normalize_objective
        self.spout_encoding=spout_encoding
        self.maxiter=maxiter
        self.jacobian=jacobian
        self.initial_scale,self.initial_distribution=initial_scale,initial_distribution
        self.rng_schedule=rng_schedule
    def raw(self,x):
        t=fields(self.time,x);i=fields(self.iron,x);s=(x.spout_no.to_numpy()==2).astype(float)
        if self.spout_encoding=='raw':s=x.spout_no.to_numpy().astype(float)
        elif self.spout_encoding=='opposite':s=1-s
        layout=self.layout
        if layout.startswith('native_'):
            refs=[self.iron,self.time] if layout.endswith('iron_time') else [self.time,self.iron]
            parts=[]
            for ref in refs:
                a=ref.design(ref.coords(x),s,ref.p)[0][:,1:]
                if 'weighted' in layout:a=a*ref.c[None,1:]
                parts.append(a)
            return np.column_stack(parts)
        if layout.startswith('weighted_'):
            t=t*self.time.c[2:];i=i*self.iron.c[2:];layout=layout[len('weighted_'):]
        if layout=='time_first':return np.c_[t,i,s]
        if layout=='spout_first':return np.c_[s,t,i]
        if layout=='iron_first':return np.c_[s,i,t]
        if layout=='iron_time_spout':return np.c_[i,t,s]
        if layout=='time_spout_iron':return np.c_[t,s,i]
        if layout=='iron_spout_time':return np.c_[i,s,t]
        if layout=='duplicate':return np.c_[s,t,s,i]
        raise ValueError(self.layout)
    def coordinates(self,x):return np.clip(self.scaler.transform(self.raw(x)),-3,3)
    def design(self,x):
        z=self.coordinates(x);lower=np.c_[np.ones(len(x)),z]
        return np.column_stack([((z@u)**3-lower@projection)/scale for u,projection,scale in self.components])
    def predict(self,x):return self.design(x)@self.coef


class RebuiltC17:
    def components(self,x):
        return self.group.predict(x)-self.time.predict(x),self.curvature.predict(x),self.cubic.predict(x)
    def predict(self,x):
        g,h,q=self.components(x)
        return self.base.predict(x)*np.exp(np.c_[.57*g-3*h,1.5*g-.5*q])

