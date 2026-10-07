"""SOURCE: conditional Iron-parent lattice; one finite certified LAD solve.

Architectural inspiration: tensorflow/lattice lattice_lib.py (hypercube
interpolation and adjacent-vertex monotonicity). Original NumPy/SciPy LP,
not TensorFlow Lattice reproduction or imported author code/weights.
"""
import os, ctypes, json, itertools, math
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
DEFAULTS={'arm':'ordered','regularization':.001,'max_epochs':1}
SEED=2026100301
FIELDS=('total_press_diff','fuel_rate')

def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:
            return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30

def guard(callback=None,pre=False):
    if available_gib()<(5.9 if pre else 5):raise MemoryError('RAM admission/reserve')
    if callback:callback()

def axis_weights(value,knots):
    """Stdlib contractable PWL partition of unity, constant residual tails."""
    if not math.isfinite(value):raise ValueError('Finite coordinate')
    if len(knots)<1 or any(not math.isfinite(v) for v in knots):raise ValueError('Knots')
    if any(b<=a for a,b in zip(knots,knots[1:])):raise ValueError('Strict knots')
    out=[0.]*len(knots)
    if value<=knots[0]:out[0]=1.;return out
    if value>=knots[-1]:out[-1]=1.;return out
    j=next(j for j in range(len(knots)-1) if knots[j]<=value<knots[j+1])
    r=(value-knots[j])/(knots[j+1]-knots[j]);out[j]=1-r;out[j+1]=r
    return out

def basis_row(values,knots):
    axes=[axis_weights(v,k) for v,k in zip(values,knots)]
    if len(values)!=3 or len(knots)!=3:raise ValueError('Three lattice axes')
    return [math.prod(weights) for weights in itertools.product(*axes)]

_DEPENDENCIES=None
def dependencies():
    global _DEPENDENCIES
    if _DEPENDENCIES is not None:
        guard();return _DEPENDENCIES
    guard(pre=True)
    import numpy as np
    from scipy.optimize import linprog
    from threadpoolctl import threadpool_limits
    _DEPENDENCIES=(np,linprog,threadpool_limits)
    return _DEPENDENCIES

class Model:
    def __init__(self,config,names,fill,knots,scale,theta):
        self.config=dict(config);self.names=list(names);self.fill=list(fill)
        self.knots=[list(v) for v in knots];self.scale=float(scale);self.theta=list(theta)
    def design(self,x,parent):
        np,_,_=dependencies();x=np.asarray(x,float);p=np.asarray(parent,float)
        if x.ndim!=2 or x.shape[1]!=22 or p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal matching parents')
        coords=[p[:,0]]
        for j,n in enumerate(FIELDS):
            v=x[:,self.names.index(n)];coords.append(np.where(np.isfinite(v),v,self.fill[j]))
        return np.asarray([basis_row(v,self.knots) for v in zip(*coords)],float).reshape(len(x),len(self.theta))
    def predict(self,x,parent):
        guard();np,_,_=dependencies();p=np.asarray(parent,float);b=self.design(x,p)
        out=p.copy();out[:,0]=np.maximum(p[:,0]+self.scale*(b@self.theta),1e-6)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Physical prediction')
        return out
    def save(self,path):
        guard()
        with open(path,'w',encoding='utf-8') as f:json.dump(self.__dict__,f,allow_nan=False)
    def diagnostics(self,x,parent):
        np,_,_=dependencies();shape=tuple(map(len,self.knots));t=np.asarray(self.theta).reshape(shape)
        slopes=[]
        for i in range(shape[0]-1):slopes.extend((1+self.scale*(t[i+1]-t[i])/(self.knots[0][i+1]-self.knots[0][i])).ravel().tolist())
        p=np.asarray(parent,float);b=self.design(x,p);raw=p[:,0]+self.scale*(b@self.theta)
        return {'total_parent_axis_slope_min':min(slopes) if slopes else 1.,'negative_vertex_slope_fraction':float(np.mean(np.asarray(slopes)<-1e-7)) if slopes else 0.,'binding_order_fraction':float(np.mean(abs(np.asarray(slopes))<1e-7)) if slopes else 0.,'correction_MAE_t':float(np.mean(abs(raw-p[:,0]))),'clamp_fraction':float(np.mean(raw<1e-6)),'parent_tail_fraction':float(np.mean((p[:,0]<self.knots[0][0])|(p[:,0]>self.knots[0][-1]))),'nonzero_basis_per_row_mean':float(np.mean((b>0).sum(1)))}
    @classmethod
    def load(cls,path):
        guard()
        with open(path,encoding='utf-8') as f:v=json.load(f)
        if v['config']['arm'] not in ('ordered','free'):raise ValueError('Serialized arm')
        if len(v['theta'])!=math.prod(map(len,v['knots'])) or not all(math.isfinite(a) for a in v['theta']):raise ValueError('Serialized vertices')
        return cls(**v)

def shape_constraints(model):
    np,_,_=dependencies();shape=tuple(map(len,model.knots));m=math.prod(shape);rows=[];rhs=[]
    # Positivity of total function at all vertices in BOTH arms.
    for index in itertools.product(*[range(n) for n in shape]):
        row=np.zeros(m);flat=np.ravel_multi_index(index,shape);row[flat]=-model.scale
        rows.append(row);rhs.append(model.knots[0][index[0]]-1e-6)
    # Total (parent+residual) monotonicity, NOT residual monotonicity.
    if model.config['arm']=='ordered':
        for i in range(shape[0]-1):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    row=np.zeros(m);row[np.ravel_multi_index((i,j,k),shape)]=model.scale
                    row[np.ravel_multi_index((i+1,j,k),shape)]=-model.scale
                    rows.append(row);rhs.append(model.knots[0][i+1]-model.knots[0][i])
    return np.asarray(rows),np.asarray(rhs)

def solve(model,x,y,parent,callback=None):
    guard(callback,pre=True);np,linprog,limits=dependencies();b=model.design(x,parent);n,m=b.shape
    # epigraph: normalized physical L1 + fixed identity-centred coefficient L1.
    mean=float(np.mean(y[:,0]));r=(y[:,0]-parent[:,0])/mean;a=model.scale*b/mean
    g,h=shape_constraints(model);zero_nm=np.zeros((n,m));eye_n=np.eye(n);eye_m=np.eye(m)
    aub=np.block([[a,-eye_n,zero_nm],[-a,-eye_n,zero_nm],[eye_m,np.zeros((m,n)),-eye_m],[-eye_m,np.zeros((m,n)),-eye_m],[g,np.zeros((len(g),n+m))]])
    bub=np.r_[r,-r,np.zeros(2*m),h]
    objective=np.r_[np.zeros(m),np.full(n,1/n),np.full(m,model.config['regularization']/m)]
    with limits(limits=1):
        result=linprog(objective,A_ub=aub,b_ub=bub,bounds=[(None,None)]*m+[(0,None)]*(n+m),method='highs',options={'threads':1,'parallel':False,'time_limit':45.,'maxiter':10000})
    guard(callback)
    if not result.success or result.status!=0:raise RuntimeError('Finite LP did not certify optimum: '+str(result.message))
    slack=bub-aub@result.x;dual=np.asarray(result.ineqlin.marginals)
    nonnegative=result.x[m:];reduced=np.asarray(result.lower.marginals)[m:]
    stationarity=objective-aub.T@dual-np.asarray(result.lower.marginals)-np.asarray(result.upper.marginals)
    primal=max(0.,float(-slack.min()),float(-nonnegative.min()))
    kkt=max(float(np.abs(stationarity).max()),float(np.abs(slack*dual).max()),float(np.abs(nonnegative*reduced).max()))
    if primal>1e-6 or kkt>1e-6:raise FloatingPointError('LP primal/KKT certificate failed')
    model.theta=result.x[:m].tolist()
    return {'LP_status':int(result.status),'LP_iterations':int(result.nit),'primal_violation':primal,'KKT_residual':kkt,'objective':float(result.fun),'linear_programs':1,'shape_constraints':len(g),'binding_shape_constraints':int((h-g@result.x[:m]<1e-7).sum())}

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback,pre=True);np,_,_=dependencies()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR own refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('free','ordered') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed recipe')
    if type(seed) is not int or seed!=SEED:raise ValueError('Fixed seed identity; deterministic solver')
    if len(names)!=22 or len(set(names))!=22 or not all(n in names for n in FIELDS):raise ValueError('Official named schema')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<16 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y[:,0]).all() or (y[:,0]<=0).any():raise ValueError('Own fit Iron only')
    if selected_settings is not None:
        if any(selected_settings.get(k)!=v for k,v in c.items()) or type(selected_settings.get('epochs')) is not int or selected_settings['epochs'] not in (0,1):raise ValueError('Own refit recipe/clock')
    fill=[];raw=[parent[:,0]]
    for name in FIELDS:
        v=x[:,names.index(name)];good=v[np.isfinite(v)];f=float(np.median(good)) if len(good) else 0.;fill.append(f);raw.append(np.where(np.isfinite(v),v,f))
    if not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Legal fit parent')
    knots=[np.unique(np.quantile(v,q)).tolist() for v,q in zip(raw,([0,.25,.5,.75,1],[0,.5,1],[0,.5,1]))]
    scale=max(float(np.median(abs(y[:,0]-np.median(y[:,0])))),1e-6)
    m=math.prod(map(len,knots));model=Model(c,names,fill,knots,scale,[0.]*m)
    # query design validation occurs after own-fit-only prep construction.
    model.design(query_x,query_parent)
    if selection_y is not None:
        sy=np.asarray(selection_y,float)
        if sy.shape!=query_parent.shape or not np.isfinite(sy[:,0]).all() or (sy[:,0]<=0).any():raise ValueError('Inner Iron clock')
    curves=[];terminal=None;selected=0;best=None;diagnostics={'linear_programs':0}
    budget=1 if selection_y is not None else selected_settings['epochs']
    for epoch in range(budget+1):
        guard(callback)
        if epoch:diagnostics.update(solve(model,x,y,parent,callback))
        fp=model.predict(x,parent);row={'epoch':epoch,'fit_Iron_MAE_t':float(np.mean(abs(fp[:,0]-y[:,0])))}
        if selection_y is not None:
            value=float(np.mean(abs(model.predict(query_x,query_parent)[:,0]-sy[:,0])));row['selection_Iron_MAE_t']=value
            if best is None or value<best-1e-10:best=value;selected=epoch;theta=model.theta.copy()
        curves.append(row)
    terminal=Model(c,names,fill,knots,scale,model.theta.copy())
    if selection_y is not None:model.theta=theta
    else:selected=budget
    diagnostics.update({'fit_rows':len(x),'lattice_shape':list(map(len,knots)),'vertices':m,'knots':knots,'ownfit_Iron_MAD_t':scale,'parent_Iron_origin':True,'Time_bitwise_parent':True,'target_units':{'Iron':'t','Time':'min'},'query_labels_only_zero_or_one_selection':True,'conditional_fields':list(FIELDS),'solver_seed_unused':True,'terminal_fit_domain':terminal.diagnostics(x,parent),'terminal_query_domain':terminal.diagnostics(query_x,query_parent),'selected_fit_domain':model.diagnostics(x,parent),'selected_query_domain':model.diagnostics(query_x,query_parent)})
    return {'model':model,'terminal_model':terminal,'prediction':model.predict(query_x,query_parent),'train_prediction':model.predict(x,parent),'selected_settings':{**c,'epochs':selected},'curves':curves,'diagnostics':diagnostics}
