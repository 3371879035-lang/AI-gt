"""Bounded four-leaf local RFM: supervised AGOP partitions versus PCA partitions.
Reuses explicitly covered global RFM primitives; only locality/split origin new.
"""
import ctypes,copy,importlib.util,pathlib
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport RAM5.9GiB')
spec=importlib.util.spec_from_file_location('_local_leaf_core',pathlib.Path(__file__).with_name('leaf_core.py'));k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
np=k.np;torch=k.torch;torch.set_num_threads(1);NATIVE=k.threadpool_limits(limits=1)
DEFAULTS=dict(arm='agop_split',depth=2,max_iterations=3,ridge=.01)
def guard(callback=None):
    if free()<5:raise MemoryError('Reserve5GiB')
    if callback:callback()
def bandwidth(z):
    d=np.sqrt(k.distance_squared(z,z,np.eye(z.shape[1])));v=d[np.triu_indices(len(z),1)];v=v[v>1e-10];return float(np.median(v)) if len(v) else 1.
def build(z,y,indices,depth,arm,callback,trace):
    guard(callback)
    if depth==0 or len(indices)<32:return dict(rows=indices)
    rows=z[indices];numeric=rows[:,:21]
    if arm=='agop_split':
        M=np.eye(z.shape[1]);bw=bandwidth(rows);target=(y[indices]-y[indices].mean())/max(y[indices].std(),1e-6)
        alpha,solve=k.solve_predictor(rows,target,M,bw,.01);learned,update=k.agop_metric(rows,M,bw,alpha,'full',callback)
        covariance=learned[:21,:21];trace.append(dict(rows=len(indices),split_source='current-node supervised AGOP',solve=solve,metric=update))
    else:
        centered=numeric-numeric.mean(0);covariance=centered.T@centered/len(rows);trace.append(dict(rows=len(indices),split_source='current-node unsupervised PCA'))
    values,vectors=np.linalg.eigh(covariance);vector=np.zeros(z.shape[1]);vector[:21]=vectors[:,-1]
    # Deterministic sign; strict threshold routing never silently row-splits ties.
    dominant=int(np.argmax(np.abs(vector)));vector*=1 if vector[dominant]>=0 else -1
    scores=rows@vector;threshold=float(np.median(scores));left=scores<=threshold;right=~left
    if min(int(left.sum()),int(right.sum()))<16:
        trace[-1]['split_aborted']='projection ties/too-small child';return dict(rows=indices)
    return dict(vector=vector,threshold=threshold,left=build(z,y,indices[left],depth-1,arm,callback,trace),right=build(z,y,indices[right],depth-1,arm,callback,trace))
def leaves(tree):
    if 'rows' in tree:return [tree]
    return leaves(tree['left'])+leaves(tree['right'])
class Model:
    def __init__(self,c,prep,tree,iteration):self.c=c;self.prep=prep;self.tree=tree;self.iteration=iteration
    def predict(self,x,parent):
        guard();parent=np.asarray(parent,float);out=parent.copy()
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Matched parent')
        if self.iteration==0:return out
        z=self.prep.transform(x)
        def route(node,idx):
            guard()
            if not len(idx):return
            if 'rows' in node:
                for start in range(0,len(idx),128):
                    take=idx[start:start+128];prediction=k.kernel(z[take],node['support'],node['M'],node['bandwidth'])@node['alpha'];out[take,1]=np.maximum(node['center']+node['scale']*prediction,1e-6)
            else:
                mask=z[idx]@node['vector']<=node['threshold'];route(node['left'],idx[mask]);route(node['right'],idx[~mask])
        with k.threadpool_limits(limits=1):route(self.tree,np.arange(len(z)))
        return out
    def save(self,path):torch.save(dict(c=self.c,prep=self.prep.__dict__,tree=self.tree,iteration=self.iteration),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=k.FitEncoding.__new__(k.FitEncoding);prep.__dict__.update(v['prep']);return cls(v['c'],prep,v['tree'],v['iteration'])
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR settings')
    c={**DEFAULTS,**{key:value for key,value in config.items() if key in DEFAULTS}}
    if c['arm'] not in ('agop_split','pca_split') or c['depth']!=2 or c['ridge']!=.01 or c['max_iterations']!=3:raise ValueError('Fixed local family')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<32 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit rows')
    if selected_settings is not None:
        if any(c[key]!=selected_settings[key] for key in DEFAULTS) or not 0<=selected_settings['epochs']<=3:raise ValueError('Own-fit fixed recipe')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner targets')
        budget=3
    prep=k.FitEncoding(x,names);z=prep.transform(x);split_trace=[]
    # Query X/labels never enter tree construction, leaf solve, bandwidth or AGOP.
    tree=build(z,y[:,1],np.arange(len(x)),2,c['arm'],callback,split_trace) if budget else dict(rows=np.arange(len(x)))
    for leaf in leaves(tree):
        idx=leaf['rows'];leaf.update(support=z[idx].copy(),M=np.eye(z.shape[1]),bandwidth=bandwidth(z[idx]),center=float(y[idx,1].mean()),scale=max(float(y[idx,1].std()),1e-6),target=(y[idx,1]-y[idx,1].mean())/max(float(y[idx,1].std()),1e-6))
    curves=[];best=float('inf');chosen=None;chosen_epoch=0
    for iteration in range(budget+1):
        guard(callback);update_trace=[]
        if iteration:
            for leaf in leaves(tree):
                guard(callback)
                if iteration>1:leaf['M'],trace=k.agop_metric(leaf['support'],leaf['M'],leaf['bandwidth'],leaf['alpha'],'full',callback)
                else:trace=dict(metric_updated=False,reason='identity first leaf solve')
                leaf['alpha'],solve=k.solve_predictor(leaf['support'],leaf['target'],leaf['M'],leaf['bandwidth'],.01);update_trace.append(dict(rows=len(leaf['rows']),metric=trace,solve=solve))
        model=Model(c,prep,tree,iteration);row=dict(epoch=iteration,fit_time_mae_min=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),leaf_updates=update_trace)
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=copy.deepcopy(model);chosen_epoch=iteration
        curves.append(row)
    if chosen is not None:model=chosen
    else:chosen_epoch=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen_epoch},curves=curves,diagnostics=dict(fit_rows=len(x),leaf_rows=[len(v['rows']) for v in leaves(tree)],split_trace=split_trace,leaf_metrics_fit_only=True,query_labels_in_fit=False,teacher_used=False,global_AGOP_previously_covered=True,full_author_xRFM_reproduction=False,seed_unused_deterministic=True))
