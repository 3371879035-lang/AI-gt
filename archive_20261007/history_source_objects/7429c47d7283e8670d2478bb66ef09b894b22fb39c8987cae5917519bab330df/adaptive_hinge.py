"""MARS/earth-inspired recursive hinges, with bounded physical-LAD refits.

Primary implementation: scikit-learn-contrib/py-earth, pinned source archive.
Local adaptation: MSE shortlist, exact positive-fit LAD forward/backward choice,
inner checkpoint instead of GCV. Not full Friedman/py-earth reproduction.
"""
import ctypes,os,numbers,pickle,hashlib,copy,warnings

def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM status')
    return s.avail/2**30

if available_gib()<5.9:raise MemoryError('Preimport reserve below5.9GiB')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy import sparse
from scipy.optimize import linprog,OptimizeWarning
from threadpoolctl import threadpool_limits

DEFAULTS=dict(arm='interaction',max_growth=12,min_support=24,shortlist=4)
QUANTILES=(.125,.25,.375,.5,.625,.75,.875)
FLOOR=.001
SOLVE_CAP=349

def guard(callback=None):
    if available_gib()<5:raise MemoryError('Available reserve below5GiB')
    if callback:callback()

class Prep:
    def __init__(self,x,names):
        a=np.asarray(x,float);self.names=list(names)
        if len(set(names))!=len(names) or 'spout_no' not in names:raise ValueError('Unique fields and nominal spout required')
        self.cat=names.index('spout_no');self.numeric=[j for j in range(len(names)) if j!=self.cat];self.categories=sorted(set(a[np.isfinite(a[:,self.cat]),self.cat].tolist()))
        z=a[:,self.numeric];self.median=np.nan_to_num(np.nanmedian(np.where(np.isfinite(z),z,np.nan),0));z=np.where(np.isfinite(z),z,self.median);self.scale=np.maximum(z.std(0),1e-6);self.dim=len(self.numeric)+len(self.categories)+1
        self.field_ids=self.numeric+[self.cat]*(len(self.categories)+1)
        self.field_names=[self.names[j] for j in self.numeric]+['spout_no='+str(v) for v in self.categories]+['spout_no=unknown']
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=len(self.names):raise ValueError('Schema differs')
        z=a[:,self.numeric];z=np.where(np.isfinite(z),z,self.median);out=np.zeros((len(a),self.dim),float);out[:,:len(self.numeric)]=np.clip((z-self.median)/self.scale,-8,8);lookup={v:j for j,v in enumerate(self.categories)}
        for i,v in enumerate(a[:,self.cat]):out[i,len(self.numeric)+lookup.get(v,len(self.categories))]=1
        return out

def factor_values(z,factor):
    j,knot,sign,field=factor
    return np.maximum(sign*(z[:,j]-knot),0.)

def raw_basis(z,terms):
    out=np.ones((len(z),len(terms)),float)
    for j,term in enumerate(terms):
        for factor in term:out[:,j]*=factor_values(z,factor)
    return out

def normalized_basis(z,terms,mean,scale):
    out=(raw_basis(z,terms)-mean)/scale;out[:,0]=1.;return out

class Solver:
    def __init__(self,center,scale,callback):self.center=center;self.scale=scale;self.callback=callback;self.calls=0;self.records=[]
    def fit(self,a,truth):
        guard(self.callback);self.calls+=1
        if self.calls>SOLVE_CAP:raise RuntimeError('Finite349LP allocation crossed')
        n,k=a.shape;design=sparse.csr_matrix(a);identity=sparse.eye(n,format='csr');zero=sparse.csr_matrix((n,n));matrix=sparse.vstack([sparse.hstack([design,-identity]),sparse.hstack([-design,-identity]),sparse.hstack([-design,zero])],format='csr');lower=(FLOOR-self.center)/self.scale;rhs=np.r_[truth,-truth,np.full(n,-lower)];cost=np.r_[np.zeros(k),np.full(n,1/n)]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
            result=linprog(cost,A_ub=matrix,b_ub=rhs,bounds=[(None,None)]*k+[(0,None)]*n,method='highs',options={'threads':1,'time_limit':10.,'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        guard(self.callback)
        if not result.success:raise RuntimeError('LAD solve failed closed '+str(result.message))
        coef=result.x[:k];pred=a@coef;violation=max(0.,float((matrix@result.x-rhs).max()));gap=abs(float(result.fun-rhs@result.ineqlin.marginals));mae=float(np.abs(pred-truth).mean());agreement=abs(mae-float(result.fun))
        if not np.isfinite(coef).all() or violation>2e-7 or gap>2e-7 or agreement>2e-7:raise FloatingPointError('LAD primal/dual/objective certificate')
        report=dict(call=self.calls,columns=k,rows=n,objective_normalized_LAD=float(result.fun),objective_physical_LAD_min=mae*self.scale,max_primal_violation=violation,dual_gap_abs=gap,objective_abs_agreement=agreement,iterations=int(result.nit),fit_min_prediction_min=float(self.center+self.scale*pred.min()))
        self.records.append(report);return coef,mae,report

def term_key(term):return tuple(sorted(term))

def screen_candidates(z,prep,terms,raw,a,truth,c,callback):
    # Exact incremental LS gain is only a finite shortlist surrogate.
    u,s,_=np.linalg.svd(a,full_matrices=False);q=u[:,s>max(1e-10,s.max()*1e-10)];residual=truth-q@(q.T@truth);existing={term_key(t) for t in terms};degree=1 if c['arm']=='additive' else 2;best=[];count=0
    for parent,term in enumerate(terms):
        guard(callback)
        if len(term)>=degree:continue
        support=raw[:,parent]>1e-12;used={f[3] for f in term}
        if int(support.sum())<2*c['min_support']:continue
        for feature,field in enumerate(prep.field_ids):
            if field in used:continue
            values=z[support,feature];knots=np.unique(np.quantile(values,QUANTILES)) if feature<len(prep.numeric) else np.array([.5])
            for knot in knots:
                left_count=int((values<knot).sum());right_count=int((values>knot).sum())
                if min(left_count,right_count)<c['min_support']:continue
                pair=[tuple(term)+((feature,float(knot),sign,field),) for sign in (1,-1)]
                if any(term_key(t) in existing for t in pair):continue
                columns=np.column_stack([raw[:,parent]*factor_values(z,t[-1]) for t in pair]);mean=columns.mean(0);scale=columns.std(0)
                if (scale<1e-9).any():continue
                columns=(columns-mean)/scale;orth=columns-q@(q.T@columns);gram=orth.T@orth;rhs=orth.T@residual;gain=max(0.,float(rhs@np.linalg.pinv(gram,rcond=1e-10)@rhs)/len(z));count+=1
                candidate=dict(parent=parent,feature=feature,field=prep.names[field],knot_normalized=float(knot),parent_support_rows=int(support.sum()),left_rows=left_count,right_rows=right_count,terms=pair,mean=mean,scale=scale,screen_MSE_gain=gain,serial=count)
                best.append(candidate);best.sort(key=lambda v:(-v['screen_MSE_gain'],v['serial']));best=best[:c['shortlist']]
    return best,count

class Model:
    def __init__(self,prep,c,terms,mean,scale,coef,center,target_scale,fit_digest):self.prep=prep;self.c=c;self.terms=terms;self.mean=mean;self.scale=scale;self.coef=coef;self.center=float(center);self.target_scale=float(target_scale);self.fit_digest=fit_digest
    def design(self,x):return normalized_basis(self.prep.transform(x),self.terms,self.mean,self.scale)
    def raw_predict(self,x):return self.center+self.target_scale*(self.design(x)@self.coef)
    def predict(self,x,parent):
        guard();parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Positive parent shape')
        out=parent.copy();out[:,1]=np.maximum(self.raw_predict(x),FLOOR);return out
    def diagnostics(self,x):
        raw=raw_basis(self.prep.transform(x),self.terms);pred=self.raw_predict(x);support=(raw>1e-12).sum(0);degrees=[len(t) for t in self.terms]
        return dict(rows=len(x),basis_terms=len(self.terms),max_degree=max(degrees),interaction_terms=sum(d==2 for d in degrees),active_coefficients=int((np.abs(self.coef)>1e-9).sum()),term_support_rows=support.tolist(),zero_query_support_terms=int((support[1:]==0).sum()),positivity_clamp_fraction=float((pred<FLOOR).mean()),raw_prediction_min=float(pred.min()),raw_prediction_max=float(pred.max()),used_fields=sorted({self.prep.names[f[3]] for t in self.terms for f in t}),parent_Time_used=False,origin='current-fit cold supervised recursive hinge dictionary',mean_normals_fit_only=True)
    def save(self,path):
        guard()
        with open(path,'wb') as f:pickle.dump({**self.__dict__,'prep':self.prep.__dict__},f,protocol=5)
    @classmethod
    def load(cls,path):
        guard()
        with open(path,'rb') as f:v=pickle.load(f)
        prep=Prep.__new__(Prep);prep.__dict__.update(v.pop('prep'));return cls(prep=prep,**v)

def validate(config,seed,settings):
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    if isinstance(seed,bool) or not isinstance(seed,numbers.Integral) or not 0<=seed<2**63:raise ValueError('Integer provenance seed')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('additive','interaction'):raise ValueError('Unknown arm')
    for k,cap in [('max_growth',12),('min_support',24),('shortlist',4)]:
        if isinstance(c[k],bool) or not isinstance(c[k],numbers.Integral) or not (0 if k=='max_growth' else 1)<=c[k]<=cap:raise ValueError('Finite budget '+k)
    if settings is not None:
        if set(settings)!=set(DEFAULTS)|{'epochs','forward_steps','prune_steps'} or any(settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Fixed settings')
        for k,cap in [('epochs',36),('forward_steps',c['max_growth']),('prune_steps',24)]:
            if isinstance(settings[k],bool) or not isinstance(settings[k],numbers.Integral) or not 0<=settings[k]<=cap:raise ValueError('Finite structural clock '+k)
        if settings['prune_steps']>2*settings['forward_steps'] or settings['epochs']!=settings['forward_steps']+settings['prune_steps']:raise ValueError('Structural clock consistency')
    return c

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR fixed own-refit')
    c=validate(config,seed,selected_settings);x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if x.ndim!=2 or x.shape[1]!=len(names) or len(x)<4 or y.shape!=(len(x),2) or query_x.ndim!=2 or query_x.shape[1]!=x.shape[1] or not len(query_x):raise ValueError('Fit/query shape')
    if not np.isfinite(y).all() or (y<=0).any():raise ValueError('Finite positive fit targets')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    with threadpool_limits(limits=1):
        prep=Prep(x,names);z=prep.transform(x);center=float(np.median(y[:,1]));target_scale=max(float(y[:,1].std()),1e-3);truth=(y[:,1]-center)/target_scale;solver=Solver(center,target_scale,callback);digest=hashlib.sha256(z.tobytes()).hexdigest();terms=[()];mean=np.zeros(1);scale=np.ones(1);a=np.ones((len(x),1));coef,risk,certificate=solver.fit(a,truth);curves=[];best=float('inf');snapshot=None;chosen=(0,0);g=0;p=0
        def model():return Model(prep,c,copy.deepcopy(terms),mean.copy(),scale.copy(),coef.copy(),center,target_scale,digest)
        def record(stage,event=None):
            nonlocal best,snapshot,chosen
            current=model();row=dict(epoch=g+p,stage=stage,forward_steps=g,prune_steps=p,fit_time_mae_min=float(np.abs(current.predict(x,parent)[:,1]-y[:,1]).mean()),LP_calls=solver.calls,solver_certificate=certificate,diagnostics=current.diagnostics(x))
            if event is not None:row['structure_event']=event
            if selection_y is not None:
                value=float(np.abs(current.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=value
                if value<best-1e-9:best=value;snapshot=current;chosen=(g,p)
            curves.append(row)
        record('fit_intercept_origin')
        forward_cap=c['max_growth'] if selected_settings is None else selected_settings['forward_steps']
        for growth in range(1,forward_cap+1):
            guard(callback);raw=raw_basis(z,terms);candidates,count=screen_candidates(z,prep,terms,raw,a,truth,c,callback)
            if not candidates:break
            accepted=None
            for candidate in candidates:
                next_terms=terms+candidate['terms'];next_mean=np.r_[mean,candidate['mean']];next_scale=np.r_[scale,candidate['scale']];next_a=normalized_basis(z,next_terms,next_mean,next_scale);next_coef,next_risk,next_certificate=solver.fit(next_a,truth)
                if accepted is None or next_risk<accepted[0]-1e-12:accepted=(next_risk,next_terms,next_mean,next_scale,next_a,next_coef,next_certificate,candidate)
            if accepted[0]>=risk-1e-9:break
            risk,terms,mean,scale,a,coef,certificate,candidate=accepted;g=growth
            event={k:copy.deepcopy(v) for k,v in candidate.items() if k not in ('mean','scale')};event.update(screened_candidates=count,exact_LAD_shortlist=len(candidates),accepted_physical_LAD_min=risk*target_scale);record('forward_pair',event)
        if selected_settings is not None and g!=forward_cap:raise RuntimeError('Own fit cannot reach selected structural growth clock; fail closed')
        prune_cap=2*g if selected_settings is None else selected_settings['prune_steps']
        for pruning in range(1,prune_cap+1):
            guard(callback);best_drop=None
            for drop in range(1,len(terms)):
                keep=[j for j in range(len(terms)) if j!=drop];next_a=a[:,keep];next_coef,next_risk,next_certificate=solver.fit(next_a,truth)
                if best_drop is None or next_risk<best_drop[0]-1e-12:best_drop=(next_risk,keep,next_coef,next_certificate,drop)
            risk,keep,coef,certificate,drop=best_drop;removed=terms[drop];terms=[terms[j] for j in keep];mean=mean[keep];scale=scale[keep];a=a[:,keep];p=pruning;record('backward_delete',dict(removed_factors=removed,remaining_terms=len(terms),exact_LAD_deletions_evaluated=len(keep)))
        current=snapshot if snapshot is not None else model();forward,prune=chosen if snapshot is not None else (g,p);settings={**c,'epochs':forward+prune,'forward_steps':forward,'prune_steps':prune};guard(callback)
        return dict(model=current,prediction=current.predict(query_x,query_parent),train_prediction=current.predict(x,parent),selected_settings=settings,curves=curves,diagnostics=current.diagnostics(query_x),solver_records=solver.records,actual_LP_calls=solver.calls)
