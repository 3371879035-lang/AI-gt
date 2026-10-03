"""Small GMDH-inspired direct-Time DAG; not a full author implementation.

Build-only coefficient estimation; fit-internal regularity labels select graph.
Duplicate X rows stay together. No worker query labels enter construction.
"""
import hashlib,json,itertools
from pathlib import Path
import numpy as np

RIDGE=1e-6
def array(x,cols=None):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or (cols is not None and a.shape[1]!=cols) or not len(a) or not np.isfinite(a).all():raise ValueError('Invalid finite nonempty matrix')
    return a
def split(x):
    # IEEE float64 little-endian rows, signed zero canonicalized. Hash sorting
    # is label/query independent. Whole duplicate groups go to one side.
    z=x.copy();z[z==0]=0
    groups={}
    for i,row in enumerate(z):
        raw=row.astype('<f8').tobytes();key=(hashlib.sha256(raw).hexdigest(),raw.hex())
        groups.setdefault(key,[]).append(i)
    build=[];reg=[];cut=int(.7*len(x));seen=0
    for key,rows in sorted(groups.items()):
        (build if seen<cut else reg).extend(rows);seen+=len(rows)
    if len(build)<8 or len(reg)<4:raise ValueError('Insufficient independent build/regularity rows')
    return np.array(build),np.array(reg)
def solve(a,y):
    # Mean squared normalized target error + ridge * sum squared slopes.
    p=np.eye(a.shape[1])*RIDGE;p[0,0]=0
    c=np.linalg.solve(a.T@a/len(a)+p,a.T@y/len(a))
    if not np.isfinite(c).all():raise ValueError('Nonfinite coefficients')
    return c
def design(u,v,stats=None):
    if stats is None:
        stats={'center':[float(u.mean()),float(v.mean())],
               'scale':[max(float(u.std()),1e-8),max(float(v.std()),1e-8)]}
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        a=(u-stats['center'][0])/stats['scale'][0];b=(v-stats['center'][1])/stats['scale'][1]
        d=np.column_stack([np.ones(len(a)),a,b,a*a,a*b,b*b])
        if 'rms' not in stats:stats['rms']=np.maximum(np.sqrt(np.mean(d*d,axis=0)),1e-8).tolist();stats['rms'][0]=1.
        d=d/np.array(stats['rms'])
    if not np.isfinite(d).all():raise ValueError('Nonfinite quadratic design')
    return d,stats
class Model:
    def __init__(self,state):self.state=state
    def features(self,x):
        s=self.state;x=array(x,len(s['names']));cols=[]
        for item in s['features']:
            j=item['index']
            if item['kind']=='numeric':cols.append((x[:,j]-item['center'])/item['scale'])
            elif item['kind']=='log':
                if np.any(x[:,j]<=0):raise ValueError('Nonpositive query for frozen log field')
                cols.append((np.log(x[:,j])-item['center'])/item['scale'])
            else:cols.append((x[:,j]==item['value']).astype(float))
        f=np.column_stack(cols)
        if not np.isfinite(f).all():raise ValueError('Nonfinite normalized fields')
        return f
    def normalized(self,x):
        s=self.state;f=self.features(x);values={f'x{i}':f[:,i] for i in range(f.shape[1])}
        for n in s['nodes']:
            d,_=design(values[n['parents'][0]],values[n['parents'][1]],n['stats'])
            values[n['id']]=d@np.asarray(n['coef'])
        if s.get('mechanism')=='residual':
            full=np.column_stack([np.ones(len(f)),f])@np.asarray(s['affine'])
            for ident in s['accepted']:full=full+values[ident]
            return full
        chosen=s['chosen']
        if chosen=='median':return np.full(len(f),s['median'])
        if chosen=='affine':return np.column_stack([np.ones(len(f)),f])@np.asarray(s['affine'])
        return values[chosen]
    def decode(self,z):
        with np.errstate(over='raise',invalid='raise',divide='raise',under='raise'):
            t=self.state['target_center']+self.state['target_scale']*z
            if self.state['link']=='log':t=np.exp(t)
        if not np.isfinite(t).all() or np.any(t<=0):raise ValueError('Invalid physical Time')
        return t
    def predict(self,x,parent=None):
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            t=self.decode(self.normalized(x))
        if not np.isfinite(t).all() or np.any(t<=0):raise ValueError('Nonpositive/nonfinite Time: invalid serving')
        if parent is None:return t
        p=array(parent,2)
        if len(p)!=len(t) or np.any(p<=0):raise ValueError('Invalid matching parent')
        out=p.copy();out[:,1]=t;return out
    def save(self,path):Path(path).write_text(json.dumps(self.state,sort_keys=True,allow_nan=False),encoding='utf-8')
    @classmethod
    def load(cls,path):
        s=json.loads(Path(path).read_text(encoding='utf-8'))
        if s.get('schema')!='gmdh_residual_composition_v1' or s.get('fixed')!={'width':8,'layers':4,'ridge':RIDGE}:raise ValueError('Invalid schema/fixed recipe')
        def finite(v):
            if isinstance(v,dict):return all(finite(q) for q in v.values())
            if isinstance(v,list):return all(finite(q) for q in v)
            return not isinstance(v,float) or np.isfinite(v)
        if not finite(s):raise ValueError('Nonfinite serialized state')
        return cls(s)

def construct(x,time,names,arm="composed",link="physical",mechanism="replacement"):
    x=array(x);time=np.asarray(time,float)
    if len(names)!=x.shape[1] or len(set(names))!=len(names) or time.shape!=(len(x),) or not np.isfinite(time).all() or np.any(time<=0):raise ValueError('Invalid fit/schema/positive targets')
    if arm!='composed' or link!='physical' or mechanism not in ('replacement','residual'):raise ValueError('Fixed composed matched link only')
    bi,ri=split(x);features=[]
    for j,name in enumerate(names):
        if name=='spout_no':
            features.extend(dict(index=j,kind='nominal',value=float(v)) for v in sorted(np.unique(x[bi,j])))
        else:
            features.append(dict(index=j,kind='numeric',center=float(x[bi,j].mean()),scale=max(float(x[bi,j].std()),1e-8)))
            if np.all(x[bi,j]>0):
                z=np.log(x[bi,j]);features.append(dict(index=j,kind='log',center=float(z.mean()),scale=max(float(z.std()),1e-8)))
    # Sorting labels within identical X groups canonicalizes arithmetic only;
    # group assignment, vocabulary and all graph IDs remain label independent.
    order=lambda idx:np.array(sorted(idx,key=lambda i:(hashlib.sha256(x[i].astype('<f8').tobytes()).hexdigest(),x[i].tobytes(),float(time[i]))))
    bi=order(bi);ri=order(ri)
    native=np.log(time) if link=='log' else time
    center=float(native[bi].mean());scale=max(float(native[bi].std()),1e-8);target=(native-center)/scale
    state=dict(schema='gmdh_residual_composition_v1',fixed=dict(width=8,layers=4,ridge=RIDGE),arm=arm,link=link,mechanism=mechanism,accepted=[],names=list(names),features=features,target_center=center,target_scale=scale,nodes=[],chosen='median',median=float(((np.log(np.median(time[bi])) if link=='log' else np.median(time[bi]))-center)/scale),diagnostics=dict(build_rows=len(bi),regularity_rows=len(ri),layers=[]))
    model=Model(state);f=model.features(x);values={f'x{i}':f[:,i] for i in range(f.shape[1])}
    state['affine']=solve(np.column_stack([np.ones(len(bi)),f[bi]]),target[bi]).tolist()
    risks={'median':float(np.mean(np.abs(time[ri]-model.decode(np.full(len(ri),state['median']))))), 'affine':float(np.mean(np.abs(time[ri]-model.decode(np.column_stack([np.ones(len(ri)),f[ri]])@state['affine']))))}
    state['diagnostics']['baseline_regular_mae']=risks.copy()
    state['chosen']=min(risks,key=lambda k:(risks[k],k));best=risks[state['chosen']];pool=list(values)
    current=np.column_stack([np.ones(len(x)),f])@np.asarray(state['affine'])
    if mechanism=='residual':state['chosen']='additive';best=risks['affine']
    for layer in range(1,2 if arm=='flat' else 5):
        if mechanism=='residual':
            model.decode(current)
            residual_target=target-current
            before=best
        else:residual_target=target
        candidates=[]
        for ordinal,(u,v) in enumerate(itertools.combinations(sorted(pool),2)):
            d,stats=design(values[u][bi],values[v][bi]);coef=solve(d,residual_target[bi]);all_d,_=design(values[u],values[v],stats);pred=all_d@coef
            if not np.isfinite(pred).all():raise ValueError('Invalid fit-internal candidate; no discard/fallback')
            risk=float(np.mean(np.abs(time[ri]-model.decode((current+pred)[ri] if mechanism=='residual' else pred[ri]))))
            if not np.isfinite(risk):raise ValueError('Invalid regularity risk')
            ident=f'L{layer}_{ordinal:04d}'
            node=dict(id=ident,parents=[u,v],stats=stats,coef=coef.tolist(),regularity_mae=risk)
            candidates.append((risk,ident,node,pred))
        if not candidates:break
        candidates.sort(key=lambda a:(a[0],a[1]));retained=candidates[:8]
        # Store every first-layer candidate for exact-control/label-separation audit.
        state['diagnostics']['layers'].append(dict(layer=layer,candidates=len(candidates),retained=[q[1] for q in retained],best_regular_mae=candidates[0][0],candidate_bindings=[q[2] for q in sorted(candidates,key=lambda q:q[1])]))
        for risk,ident,node,pred in retained:state['nodes'].append(node);values[ident]=pred
        layer_best=candidates[0][0]
        if layer_best<best-1e-10:
            best=layer_best
            if mechanism=='residual':
                state['accepted'].append(candidates[0][1]);current=current+candidates[0][3]
            else:state['chosen']=candidates[0][1]
        if mechanism=='residual':
            trace=state['diagnostics']['layers'][-1]
            trace.update(before_regular_mae=before,accepted=state['accepted'][-1] if layer_best<before-1e-10 else None,after_regular_mae=best,residual_target_identity_max_abs=float(np.max(np.abs(residual_target[bi]-(target[bi]-(current[bi]-candidates[0][3][bi] if layer_best<before-1e-10 else current[bi]))))))
            model.decode(current)
            if layer_best>=before-1e-10:break
        # Progress is relative to previous polynomial layer, not the global
        # affine/median serving incumbent. First layer always supplies a pool.
        if layer>1 and layer_best>=previous_polynomial_best-1e-10:break
        previous_polynomial_best=layer_best
        pool=sorted(set([f'x{i}' for i in range(f.shape[1])]+[q[1] for q in retained]))
    state['diagnostics']['chosen_regular_mae']=best
    state['diagnostics']['coefficient_rows']='build_only; regularity trains topology, not coefficients'
    # All errors in physical Time; native squared risk is reported separately.
    prediction=model.predict(x)
    state['diagnostics']['errors']={}
    for label,idx in [('build',bi),('regularity',ri),('fit',np.arange(len(x)))]:
        residual=prediction[idx]-time[idx]
        state['diagnostics']['errors'][label]=dict(rows=len(idx),mae=float(np.abs(residual).mean()),rmse=float(np.sqrt(np.mean(residual**2))),bias=float(residual.mean()),native_mse=float(np.mean((model.normalized(x)[idx]-target[idx])**2)))
    state['diagnostics']['error_identity']='fit MAE = build fraction * build MAE + regularity fraction * regularity MAE; regularity adaptively trains topology'
    return model

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR algorithm-rebuild refit')
    if set(config)-{'mechanism'}:raise ValueError('No recipe sweeps')
    arm='composed';link='physical';mechanism=config.get('mechanism','replacement');settings=dict(mechanism=mechanism,link=link,arm=arm,width=8,layers=4,ridge=RIDGE,rebuild_current_fit=True,query_labels_used_for_graph=False)
    if selected_settings is not None and selected_settings!=settings:raise ValueError('Changed fixed algorithm')
    x=array(x);y=array(y,2)
    if len(x)!=len(y) or np.any(y<=0):raise ValueError('Bad fit targets')
    if callback:callback()
    model=construct(x,y[:,1],names,arm,link,mechanism)
    pred=model.predict(query_x,query_parent);train=model.predict(x,parent)
    row=dict(stage='fixed_algorithm_rebuilt',fit_time_mae=float(np.abs(train[:,1]-y[:,1]).mean()),diagnostics=model.state['diagnostics'])
    if selection_y is not None:
        sy=array(selection_y,2)
        if sy.shape!=pred.shape or np.any(sy<=0):raise ValueError('Bad query targets')
        row['selection_time_mae']=float(np.abs(sy[:,1]-pred[:,1]).mean())
    return dict(model=model,prediction=pred,train_prediction=train,selected_settings=settings,curves=[row])
