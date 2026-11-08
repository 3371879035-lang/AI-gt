"""Report-derived C17 modules. All parameter fitting uses the supplied X/y only."""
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

class Curvature:
    def __init__(self,clip=3.,center='train_mean',lower='derivative',signal='innovation',scaling='after_projection',output_clip=None):
        self.clip,self.center,self.lower,self.signal=clip,center,lower,signal
        self.scaling,self.output_clip=scaling,output_clip
    def raw(self,x):
        z=(x[CORE].to_numpy()-self.location)/self.std
        if self.clip is not None:z=np.clip(z,-self.clip,self.clip)
        quad=np.column_stack([z[:,i]*z[:,j] for i in range(len(CORE)) for j in range(i,len(CORE))])
        first=fields(self.ref,x,1);second=fields(self.ref,x,2)
        high=(second[:,:,None]*quad[:,None,:]).reshape(len(x),-1)
        if self.lower=='clipped_response':
            response=np.c_[fields(self.time,x),fields(self.ref,x),(x.spout_no.to_numpy()==2)]
            return high,np.c_[np.ones(len(x)),z,np.clip(self.response_scale.transform(response),-3,3)]
        low=[np.ones(len(x)),z,first,(first[:,:,None]*z[:,None,:]).reshape(len(x),-1)]
        if self.lower in ['response','quadratic']:low.append(fields(self.ref,x,0))
        if self.lower=='quadratic':low.append(quad)
        return high,np.column_stack(low)
    def design(self,x):
        a,l=self.raw(x);a=a-l@self.projection
        if self.lower=='clipped_response':
            a=(a-self.feature_mean)/self.scale
            return a if self.output_clip is None else np.clip(a,-self.output_clip,self.output_clip)
        return a/self.scale
    def fit(self,x,y,context,reference,p8,time_reference):
        self.ref=deepcopy(reference);source=context if self.center.startswith('public') else x
        if self.lower=='clipped_response':
            self.time=deepcopy(time_reference)
            response=np.c_[fields(self.time,x),fields(self.ref,x),(x.spout_no.to_numpy()==2)]
            self.response_scale=StandardScaler().fit(response)
        raw=source[CORE].to_numpy();self.location=np.median(raw,0) if self.center.endswith('median') else raw.mean(0)
        self.std=raw.std(0);a,l=self.raw(x)
        self.projection=np.linalg.lstsq(l,a,rcond=1e-10)[0];remainder=a-l@self.projection
        if self.lower=='clipped_response':
            self.scale=StandardScaler().fit(a if self.scaling=='before_projection' else remainder).scale_
            self.feature_mean=remainder.mean(0);a=self.design(x)
        else:self.scale=StandardScaler(with_mean=False).fit(remainder).scale_;a=remainder/self.scale
        residual=np.log(y/p8);r=residual[:,0]-.38*residual[:,1] if self.signal=='innovation' else residual[:,0]
        r=r-r.mean();self.coef=np.linalg.solve(a.T@a+100000*np.eye(a.shape[1]),a.T@r)
        self.diagnostics=dict(dimensions=a.shape[1],alpha=100000,center=self.center,input_clip=self.clip,lower=self.lower,signal=self.signal)
        return self
    def predict(self,x):return self.design(x)@self.coef

class HierarchyCurvature:
    """Quadratic modulation after removing lower degrees of the same derivative."""
    def __init__(self,clip=3.,lower_mode='all',groupwise=False,output_clip=6.,alpha=100000.,rcond=1e-10,signal='raw'):
        self.clip,self.lower_mode,self.groupwise=clip,lower_mode,groupwise
        self.output_clip,self.alpha,self.rcond,self.signal=output_clip,alpha,rcond,signal
    def matrices(self,x):
        z=self.input_scale.transform(x[CORE])
        if self.clip is not None:z=np.clip(z,-self.clip,self.clip)
        quad=np.column_stack([z[:,i]*z[:,j] for i in range(12) for j in range(i,12)])
        d=fields(self.ref,x,2)
        high=(d[:,:,None]*quad[:,None,:]).reshape(len(x),-1)
        lows=[]
        for j in range(5) if self.groupwise else [None]:
            local=d[:,j:j+1] if j is not None else d
            parts=[np.ones(len(x)),z]
            if self.lower_mode in ['all','derivative']:parts.append(local)
            if self.lower_mode in ['all','modulation']:parts.append((local[:,:,None]*z[:,None,:]).reshape(len(x),-1))
            lows.append(np.column_stack(parts))
        return high,lows
    def remainder(self,x):
        high,lows=self.matrices(x)
        if self.groupwise:
            return np.column_stack([high[:,j*78:(j+1)*78]-lows[j]@self.projection[j] for j in range(5)])
        return high-lows[0]@self.projection[0]
    def design(self,x):
        a=(self.remainder(x)-self.feature_mean)/self.scale
        return a if self.output_clip is None else np.clip(a,-self.output_clip,self.output_clip)
    def fit(self,x,y,context,reference,p8,time_reference):
        self.ref=deepcopy(reference);self.input_scale=StandardScaler().fit(x[CORE])
        high,lows=self.matrices(x)
        self.projection=[np.linalg.lstsq(l,high[:,j*78:(j+1)*78] if self.groupwise else high,rcond=self.rcond)[0] for j,l in enumerate(lows)]
        a=self.remainder(x);self.feature_mean=a.mean(0);std=a.std(0)
        # Five categorical-square directions lie in the lower-degree span.
        # The scale floor keeps roundoff in those zero directions at zero scale.
        self.scale=np.maximum(std,1e-6);a=self.design(x)
        residual=np.log(y/p8);r=residual[:,0]-.38*residual[:,1] if self.signal=='innovation' else residual[:,0]
        r-=r.mean();self.coef=np.linalg.solve(a.T@a+self.alpha*np.eye(a.shape[1]),a.T@r)
        self.diagnostics=dict(dimensions=a.shape[1],alpha=self.alpha,input_clip=self.clip,lower_mode=self.lower_mode,groupwise=self.groupwise,output_clip=self.output_clip,null_columns=int(np.sum(std<1e-10)),minimum_projected_scale=float(std.min()),signal=self.signal)
        return self
    def predict(self,x):return self.design(x)@self.coef

class PreclippedHierarchyCurvature(HierarchyCurvature):
    """Normalize and bound the two dictionaries before the lower-order projection."""
    def __init__(self,pre_high_clip=8.,pre_low_clip=6.,**kwargs):
        super().__init__(**kwargs)
        self.pre_high_clip,self.pre_low_clip=pre_high_clip,pre_low_clip
    def matrices(self,x):
        high,lows=super().matrices(x)
        high=np.clip(self.high_scale.transform(high),-self.pre_high_clip,self.pre_high_clip)
        lows=[np.c_[np.ones(len(x)),np.clip(sc.transform(low[:,1:]),-self.pre_low_clip,self.pre_low_clip)] for low,sc in zip(lows,self.low_scales)]
        return high,lows
    def fit(self,x,y,context,reference,p8,time_reference):
        self.ref=deepcopy(reference);self.input_scale=StandardScaler().fit(x[CORE])
        high,lows=super().matrices(x)
        self.high_scale=StandardScaler().fit(high)
        self.low_scales=[StandardScaler().fit(low[:,1:]) for low in lows]
        super().fit(x,y,context,reference,p8,time_reference)
        self.diagnostics.update(pre_projection_high_clip=self.pre_high_clip,pre_projection_low_clip=self.pre_low_clip)
        return self

class CubicPursuit:
    def __setstate__(self,state):
        state.setdefault('spout_encoding','binary')
        state.setdefault('maxiter',25)
        state.setdefault('jacobian','analytic')
        state.setdefault('initial_scale',1.)
        state.setdefault('initial_distribution','normal')
        state.setdefault('rng_schedule','sequential')
        self.__dict__.update(state)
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
    def fit(self,x,residual,time,iron):
        self.time,self.iron=deepcopy(time),deepcopy(iron);self.scaler=StandardScaler().fit(self.raw(x))
        z=self.coordinates(x);lower=np.c_[np.ones(len(x)),z];inverse=np.linalg.pinv(lower)
        target=np.asarray(residual)-np.mean(residual);r=target.copy();rng=np.random.RandomState(self.seed) if self.legacy_rng else np.random.default_rng(self.seed)
        def sample_starts(stage):
            constructor=np.random.RandomState if self.legacy_rng else np.random.default_rng
            if self.rng_schedule=='sequential':generators=[rng]
            elif self.rng_schedule=='stage':generators=[constructor(self.seed+stage)]
            elif self.rng_schedule=='stage100':generators=[constructor(self.seed+100*stage)]
            elif self.rng_schedule=='start':generators=[constructor(self.seed+3*stage+j) for j in range(3)]
            elif self.rng_schedule=='start100':generators=[constructor(self.seed+100*stage+j) for j in range(3)]
            elif self.rng_schedule=='shared_start':generators=[constructor(self.seed+j) for j in range(3)]
            else:raise ValueError(self.rng_schedule)
            if len(generators)==1:
                a=generators[0].normal(size=(3,z.shape[1])) if self.initial_distribution=='normal' else generators[0].uniform(-1,1,size=(3,z.shape[1]))
            else:
                a=np.stack([g.normal(size=z.shape[1]) if self.initial_distribution=='normal' else g.uniform(-1,1,size=z.shape[1]) for g in generators])
            return self.initial_scale*a
        shared_starts=sample_starts(0) if self.reuse_starts else None
        self.components=[];columns=[];self.diagnostics=[]
        for stage in range(3):
            rp=r-lower@(inverse@r);energy=r@r
            def objective(v):
                norm=np.linalg.norm(v);u=v/norm;q=z@u;g=q**3;g-=lower@(inverse@g)
                numerator=rp@g;denominator=g@g
                value=-numerator*numerator/(denominator*energy)
                if self.jacobian!='analytic':return value if self.normalize_objective else value*energy
                jac=3*q[:,None]**2*z
                grad=-2*numerator/denominator*(jac.T@rp-numerator/denominator*(jac.T@g))/energy
                grad=(grad-u*(u@grad))/norm
                return (value,grad) if self.normalize_objective else (value*energy,grad*energy)
            starts=shared_starts if self.reuse_starts else sample_starts(stage)
            if self.normalize_starts:starts=starts/np.linalg.norm(starts,axis=1)[:,None]
            options={'maxiter':self.maxiter[stage] if isinstance(self.maxiter,list) else self.maxiter,
                     'gtol':self.gtol[stage] if isinstance(self.gtol,list) else self.gtol}
            if self.method=='L-BFGS-B':options['ftol']=self.ftol[stage] if isinstance(self.ftol,list) else self.ftol
            fits=[minimize(objective,initial,jac=True if self.jacobian=='analytic' else self.jacobian,method=self.method,options=options) for initial in starts]
            fit=min(fits,key=lambda f:f.fun);u=fit.x/np.linalg.norm(fit.x)
            raw=(z@u)**3;projection=inverse@raw;column=raw-lower@projection;scale=column.std();column/=scale
            self.components.append((u,projection,scale));columns.append(column)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(fit.fun if self.normalize_objective else fit.fun/energy),iterations=int(fit.nit),success=bool(fit.success)))
            a=np.column_stack(columns);co=np.linalg.solve(a.T@a+self.direction_alpha*np.eye(len(columns)),a.T@target)
            r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(3),a.T@target)
        return self
    def design(self,x):
        z=self.coordinates(x);lower=np.c_[np.ones(len(x)),z]
        return np.column_stack([((z@u)**3-lower@projection)/scale for u,projection,scale in self.components])
    def predict(self,x):return self.design(x)@self.coef

class RebuiltC17:
    def fit(self,x,y,context,base,config):
        self.base=base;self.time=base.base.time
        p=base.predict(x);p8=base.base.base.r12.base.base.predict(x)
        self.group=GroupedLattice(**config['group']).fit(x,y,context,self.time)
        curvature_config=dict(config['curvature']);family=curvature_config.pop('family','legacy')
        if family=='hierarchy_flexible':
            from flexible_curvature import FlexibleCurvature
            curvature_class=FlexibleCurvature
        elif family=='hierarchy_finite':
            from projection_curvature import FiniteDifferenceCurvature
            curvature_class=FiniteDifferenceCurvature
        elif family=='restored_curvature':
            from restored_curvature import RestoredCurvature
            curvature_class=RestoredCurvature
        elif family=='layout_curvature':
            from layout_curvature import LayoutCurvature
            curvature_class=LayoutCurvature
        else:curvature_class={'legacy':Curvature,'hierarchy':HierarchyCurvature,'hierarchy_preclip':PreclippedHierarchyCurvature}[family]
        self.curvature=curvature_class(**curvature_config).fit(x,y,context,base.base.iron,p8,self.time)
        from joint_log_cubic import JointLogCubic
        self.cubic=JointLogCubic(**config['cubic']).fit(x,np.log(y[:,1]/p[:,1]),self.time,base.base.iron)
        return self
    def components(self,x):
        return self.group.predict(x)-self.time.predict(x),self.curvature.predict(x),self.cubic.predict(x)
    def predict(self,x):
        g,h,q=self.components(x)
        return self.base.predict(x)*np.exp(np.c_[.57*g-3*h,1.5*g-.5*q])

