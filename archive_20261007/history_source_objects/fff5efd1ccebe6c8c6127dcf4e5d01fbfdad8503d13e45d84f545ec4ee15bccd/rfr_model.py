"""Complementary-head functional representation gradients.

Each current head excludes the rows on which its gradient is evaluated.
The shared representation has already used both roles' labels; this is NOT
end-to-end honesty or a fresh-split statistical guarantee. Deployment uses
one full-FIT head. No teacher outputs, synthetic prior or query targets.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,hashlib
import numpy as np
from legacy_rfr import RFRModel as LegacyRFRModel,head_solve,loss_derivatives,line_search,metric

def roles(ids,seed):
    ids=np.asarray(ids)
    if ids.ndim!=1 or len(ids)<12 or len(set(ids.tolist()))!=len(ids):raise ValueError('Unique actual FIT IDs required')
    keys=[hashlib.sha256((str(seed)+':'+str(s)).encode('utf-8')).hexdigest() for s in ids]
    order=np.argsort(keys,kind='stable');return order[::2],order[1::2]

def cross_heads(phi,y,role_indices,full_units):
    """Each estimator has its own role target units; opposite labels absent.

    Common FIT units only convert predictions into the declared risk units.
    Perturbing B labels leaves head A and A units exactly unchanged, although
    the public risk weighting/global deployment units may change.
    """
    pred=np.zeros_like(y);effective=np.empty((len(y),phi.shape[1],2));heads=[];stations=[]
    for train,evaluate in ((role_indices[0],role_indices[1]),(role_indices[1],role_indices[0])):
        unit=y[train].mean(0);w,stat=head_solve(phi[train],y[train]/unit,'smooth_absolute',.01,.0001)
        common=w*(unit/full_units)[None,:]
        pred[evaluate]=np.column_stack((np.ones(len(evaluate)),phi[evaluate]))@common
        effective[evaluate]=common[1:][None,:,:]
        heads.append(dict(coefficients=w,units=unit,train_indices=train.copy(),evaluate_indices=evaluate.copy()))
        stations.extend(stat['head_stationarity'])
    return pred,effective,heads,dict(cross_head_stationarity=max(stations))

def cross_gradient(phi,y,role_indices,full_units):
    pred,effective,heads,stat=cross_heads(phi,y,role_indices,full_units)
    _,g,_=loss_derivatives(pred-y/full_units,'smooth_absolute',.01)
    gradient=np.einsum('nt,nwt->nw',g,effective)
    return pred,effective,gradient,heads,stat

def fit_direction(features,gradient):
    n=len(features);norm=float(np.linalg.norm(gradient))
    if norm<=1e-14:return np.zeros((features.shape[1],gradient.shape[1])),dict(gradient_norm=norm,direction_rms=0.,direction_alignment=0.)
    negative=-np.sqrt(n)*gradient/norm
    A=np.linalg.solve(features.T@features/n+.0001*np.eye(features.shape[1]),features.T@negative/n)
    direction=features@A
    return A,dict(gradient_norm=norm,direction_rms=float(np.sqrt(np.mean(np.sum(direction**2,axis=1)))),direction_alignment=float(-np.sum(direction*gradient)/n))

class RFRModel(LegacyRFRModel):
    def fit(self,x,y,selection=None,fixed=None,seed=0,fit_ids=None):
        if self.cfg['mechanism']!='crossfit_representation':
            return super().fit(x,y,selection=selection,fixed=fixed,seed=seed)
        if self.cfg.get('risk')!='smooth_absolute':raise ValueError('Frozen smooth-absolute risk only')
        raw=self._raw(x);y=np.asarray(y,dtype=np.float64)
        if y.shape!=(len(raw),2) or not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Positive FIT dual targets required')
        if fit_ids is None or len(fit_ids)!=len(raw):raise ValueError('Actual FIT IDs required')
        self.role_indices=roles(fit_ids,seed);self.role_ids=[np.asarray(fit_ids)[ix].copy() for ix in self.role_indices]
        self.center=raw.mean(0);self.scale=np.maximum(raw.std(0),1e-8);self.units=y.mean(0)
        z=self._z(x);target=y/self.units;rng=np.random.default_rng(seed)
        width=int(self.cfg['width']);random_features=int(self.cfg['random_features'])
        self.initial_matrix=rng.normal(size=(22,width-22))/np.sqrt(22);self.initial_bias=rng.uniform(-1,1,size=width-22)
        self.layers=[];phi=self._phi0(z);self.head,hstat=head_solve(phi,target,'smooth_absolute',.01,.0001)
        maxlayers=int(fixed if fixed is not None else self.cfg['max_layers']);chosen=0;bestscore=-float('inf');best=None;curves=[]
        if not 0<=maxlayers<=self.cfg['max_layers']:raise ValueError('Completed maximum depth exceeded')
        role_hashes=[hashlib.sha256(np.asarray(ix).tobytes()).hexdigest() for ix in self.role_ids]
        def record(step,event):
            nonlocal chosen,bestscore,best
            p=self._prediction(phi,self.head)
            row=dict(step=step,training=metric(y,p),floor_fraction=float(np.mean(np.column_stack((np.ones(len(phi)),phi))@self.head<.001)),
                     representation_rms=float(np.sqrt(np.mean(phi**2))),role_counts=[len(i) for i in self.role_indices],role_ID_hashes=role_hashes,
                     deployment_head_full_FIT=True,head_excludes_own_evaluated_row=True,end_to_end_honesty=False,**hstat,**event)
            if selection is not None and fixed is None:
                row['selection']=metric(selection[1],self.predict(selection[0]))
                if row['selection']['score']>bestscore:
                    chosen=step;bestscore=row['selection']['score'];best=copy.deepcopy((self.layers,self.head))
            curves.append(row)
        record(0,{})
        for step in range(1,maxlayers+1):
            layer=dict(random_matrix=rng.normal(size=(width+22,random_features))/np.sqrt(width+22),random_bias=rng.uniform(-1,1,size=random_features))
            F=self._features(z,phi,layer)
            cp,effective,G,heads,stat=cross_gradient(phi,y,self.role_indices,self.units)
            A,event=fit_direction(F,G);direction=F@A
            pdir=np.einsum('nw,nwt->nt',direction,effective)
            alpha=line_search(cp,pdir,target,'smooth_absolute',.01)
            layer.update(A=A,alpha=.5*alpha);updated=phi+layer['alpha']*direction
            before=float(loss_derivatives(cp-target,'smooth_absolute',.01)[0].mean())
            after=float(loss_derivatives(cp+layer['alpha']*pdir-target,'smooth_absolute',.01)[0].mean())
            if after>before+1e-10:raise FloatingPointError('Cross-head convex line search increased frozen-head risk')
            event.update(stat,alpha=float(alpha),representation_change_rms=float(np.sqrt(np.mean((updated-phi)**2))),
                         cross_fixed_head_loss_before=before,cross_fixed_head_loss_after=after,
                         cross_predictions_rms=float(np.sqrt(np.mean(cp**2))),cross_to_full_prediction_rms=float(np.sqrt(np.mean((cp-np.column_stack((np.ones(len(phi)),phi))@self.head)**2))),
                         common_target_units_used_for_risk=True,head_units_only_from_own_role=True)
            self.layers.append(layer);phi=updated;self.head,hstat=head_solve(phi,target,'smooth_absolute',.01,.0001,self.head)
            refit_cp,_,_,_=cross_heads(phi,y,self.role_indices,self.units)
            event['cross_reestimated_head_loss_after']=float(loss_derivatives(refit_cp-target,'smooth_absolute',.01)[0].mean())
            event['gradient_is_partial_with_current_heads_frozen']=True
            record(step,event)
        if best is not None:self.layers,self.head=best
        return dict(steps=chosen if best is not None else maxlayers,curves=curves,parameters=int(self.initial_matrix.size+self.initial_bias.size+self.head.size+sum(l['A'].size+l['random_matrix'].size+l['random_bias'].size+1 for l in self.layers)),
                    independent_raw22=True,teacher_slots_read=False,external_weights_used=False,selection_used_only_for_completed_checkpoint=selection is not None and fixed is None,fixed_ignores_selection=fixed is not None,
                    gradient_head_label_roles_disjoint=True,end_to_end_honesty=False,deployment_head_full_FIT=True)

def create(cfg):return RFRModel(cfg)
