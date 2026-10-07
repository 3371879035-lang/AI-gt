"""Model-owned multigene symbolic topology learning; not an Operon reproduction."""
import ctypes,copy,hashlib,json,pathlib
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport5.9GiB')
import numpy as np
from threadpoolctl import threadpool_limits
NATIVE=threadpool_limits(limits=1)
FIXED=dict(population=16,max_epochs=24,genes=4,max_nodes=15,max_depth=4,irls_steps=12,ridge=1e-6,smoothing=.01)
OPS=('add','sub','mul','div','tanh','logabs')
def guard(callback=None):
    if free()<5:raise MemoryError('Runtime reserve5GiB')
    if callback:callback()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=self.names.index('spout_no');self.num=[j for j in range(len(names)) if j!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        f=np.where(np.isfinite(x),x,self.center);self.scale=np.maximum(f[:,self.num].std(0),1e-6);self.levels=sorted(set(f[:,self.cat].tolist()))
    def transform(self,x):
        f=np.where(np.isfinite(x),x,self.center);cats=np.column_stack([f[:,self.cat]==v for v in self.levels]);return np.c_[np.clip((f[:,self.num]-self.center[self.num])/self.scale,-8,8),cats,~cats.any(1)]
    def state(self):return dict(names=self.names,cat=self.cat,num=self.num,center=self.center.tolist(),scale=self.scale.tolist(),levels=self.levels)
    @classmethod
    def restore(cls,s):
        p=cls.__new__(cls);p.__dict__.update(s);p.center=np.asarray(p.center);p.scale=np.asarray(p.scale);return p
def count(t):return 1 if t[0]=='x' else 1+sum(count(q) for q in t[1:])
def depth(t):return 1 if t[0]=='x' else 1+max(depth(q) for q in t[1:])
def evaluate(t,z):
    op=t[0]
    if op=='x':return z[:,int(t[1])]
    a=evaluate(t[1],z)
    if op=='tanh':v=np.tanh(a)
    elif op=='logabs':v=np.log1p(np.abs(a))
    else:
        b=evaluate(t[2],z)
        if op=='add':v=a+b
        elif op=='sub':v=a-b
        elif op=='mul':v=a*b
        elif op=='div':v=a/(1+np.abs(b))
        else:raise ValueError('Unknown symbolic op')
    return np.clip(v,-64,64)
def random_tree(rng,width,limit=4):
    if limit<=1 or rng.random()<.35:return ['x',int(rng.integers(width))]
    op=OPS[int(rng.integers(len(OPS)))];a=random_tree(rng,width,limit-1)
    t=[op,a] if op in ('tanh','logabs') else [op,a,random_tree(rng,width,limit-1)]
    return t if count(t)<=15 else ['x',int(rng.integers(width))]
def paths(t):
    out=[()]
    if t[0]!='x':
        for j in range(1,len(t)):out.extend((j,)+p for p in paths(t[j]))
    return out
def subtree(t,path):
    for j in path:t=t[j]
    return t
def replace(t,path,replacement):
    if not path:return copy.deepcopy(replacement)
    t=copy.deepcopy(t);q=t
    for j in path[:-1]:q=q[j]
    q[path[-1]]=copy.deepcopy(replacement);return t
def offspring(rng,pop,width):
    def tournament():
        ix=rng.integers(len(pop),size=3);return min((pop[int(j)] for j in ix),key=lambda v:(v['risk'],v['hash']))
    parent=tournament();donor=tournament();genes=copy.deepcopy(parent['genes']);j=int(rng.integers(4));where=paths(genes[j]);path=where[int(rng.integers(len(where)))];mode=rng.random()
    if mode<.5:
        tree=donor['genes'][int(rng.integers(4))];choices=paths(tree);replacement=subtree(tree,choices[int(rng.integers(len(choices)))])
    else:replacement=random_tree(rng,width,1+int(rng.integers(3)))
    proposal=replace(genes[j],path,replacement)
    accepted=count(proposal)<=15 and depth(proposal)<=4
    if accepted:genes[j]=proposal
    else:genes[j]=random_tree(rng,width)
    return genes,dict(parent_hash=parent['hash'],donor_hash=donor['hash'],operator='subtree_crossover' if mode<.5 else 'subtree_mutation',bounded_replacement_accepted=accepted)
def design(z,genes,stats=None):
    raw=np.column_stack([evaluate(t,z) for t in genes])
    if stats is None:stats=dict(center=raw.mean(0).tolist(),scale=np.maximum(raw.std(0),1e-6).tolist())
    return np.c_[np.ones(len(z)),z,(raw-np.asarray(stats['center']))/np.asarray(stats['scale'])],stats
def estimate(z,target,genes,center,scale):
    a,stats=design(z,genes);v=(target-center)/scale;pen=np.eye(a.shape[1])*FIXED['ridge'];pen[0,0]=0;coef=np.linalg.solve(a.T@a/len(a)+pen,a.T@v/len(a));start=None;end=None
    def objective(c):return float(np.sqrt((a@c-v)**2+FIXED['smoothing']**2).mean()+c@pen@c/2)
    start=objective(coef)
    for _ in range(12):
        w=1/np.sqrt((a@coef-v)**2+FIXED['smoothing']**2);coef=np.linalg.solve(a.T@(w[:,None]*a)/len(a)+pen,a.T@(w*v)/len(a))
    end=objective(coef);pred=np.maximum(center+scale*(a@coef),1e-6);risk=float(np.abs(pred-target).mean())
    if not np.isfinite(coef).all() or not np.isfinite(risk):raise FloatingPointError('Invalid symbolic fit')
    return dict(genes=genes,hash=digest(genes),stats=stats,coef=coef.tolist(),risk=risk,nodes=sum(count(t) for t in genes),smooth_objective_start=start,smooth_objective_end=end)
class Model:
    def __init__(self,c,prep,center=0.,scale=1.,candidate=None):self.c=c;self.prep=prep;self.center=center;self.scale=scale;self.candidate=candidate
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Positive matched parent')
        if self.candidate is not None:
            a,_=design(self.prep.transform(x),self.candidate['genes'],self.candidate['stats']);p[:,1]=np.maximum(self.center+self.scale*(a@np.asarray(self.candidate['coef'])),1e-6)
        return p
    def save(self,path):pathlib.Path(path).write_text(json.dumps(dict(schema='symbolic_multigene_v1',c=self.c,prep=self.prep.state(),center=self.center,scale=self.scale,candidate=self.candidate),allow_nan=False),'utf-8')
    @classmethod
    def load(cls,path):
        guard();s=json.loads(pathlib.Path(path).read_text('utf-8'))
        if s['schema']!='symbolic_multigene_v1' or any(s['c'][k]!=v for k,v in FIXED.items()):raise ValueError('Frozen model schema')
        return cls(s['c'],Prep.restore(s['prep']),s['center'],s['scale'],s['candidate'])
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR refit')
    if set(config)-{'arm'} or config.get('arm','evolution') not in ('evolution','random_search'):raise ValueError('Fixed symbolic pair')
    c={**FIXED,'arm':config.get('arm','evolution')};x=np.asarray(x,float);y=np.asarray(y,float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit targets')
    if selected_settings is not None:
        if any(selected_settings[k]!=v for k,v in c.items()) or not 0<=selected_settings['epochs']<=24:raise ValueError('Fixed ownfit settings')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner labels')
        budget=24
    prep=Prep(x,list(names));z=prep.transform(x);center=float(np.median(y[:,1]));scale=max(float(np.median(np.abs(y[:,1]-center))),1e-6);rng=np.random.default_rng(int(seed));anchor=Model(c,prep);model=anchor;full=None;population=[];champion=None;trace=[]
    curves=[dict(epoch=0,fit_time_mae_min=float(np.abs(np.asarray(parent)[:,1]-y[:,1]).mean()))];chosen=0;best=float('inf')
    if selection_y is not None:best=float(np.abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());curves[0]['selection_time_mae_min']=best
    for epoch in range(1,budget+1):
        guard(callback);new=[];lineage=[]
        for _ in range(16):
            guard(callback)
            if epoch==1 or c['arm']=='random_search':genes=[random_tree(rng,z.shape[1]) for _ in range(4)];relation=dict(operator='independent_random',parent_hash=None,donor_hash=None)
            else:genes,relation=offspring(rng,population,z.shape[1])
            v=estimate(z,y[:,1],genes,center,scale);new.append(v);lineage.append(dict(candidate_hash=v['hash'],nodes=v['nodes'],fit_MAE_min=v['risk'],**relation))
        pool=sorted(population+new,key=lambda v:(v['risk'],v['nodes'],v['hash']));population=pool[:16];champion=population[0];full=Model(c,prep,center,scale,copy.deepcopy(champion));row=dict(epoch=epoch,fit_time_mae_min=champion['risk'],winner_hash=champion['hash'],winner_nodes=champion['nodes'],smooth_objective_start=champion['smooth_objective_start'],smooth_objective_end=champion['smooth_objective_end'],candidate_fits=16*epoch)
        if selection_y is not None:
            metric=float(np.abs(full.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(full)
        else:chosen=epoch;model=full
        curves.append(row);trace.append(dict(epoch=epoch,population_hash=digest([v['hash'] for v in population]),candidate_lineage=lineage))
    diagnostics=dict(fit_rows=len(x),candidate_fits=16*budget,irls_solves=12*16*budget,fit_only_topology=True,query_labels_in_graph=False,parent_Time_in_training=False,Iron_serving_unchanged=True,student_inputs_raw_X_only=True,raw_prep_width=z.shape[1],supervised_lineage_trace=trace,origin='Cold robust affine-plus-symbolic function; exact parent0 comparison',objective='12step IRLS smoothL1+ridge; fitness physical hardTime MAE',full_author_reproduction=False)
    return dict(model=model,learned_model=full,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
