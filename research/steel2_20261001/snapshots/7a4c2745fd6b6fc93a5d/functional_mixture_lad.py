"""Learn a whole functional mixture by exact LAD on excluding OOF teachers.

Different from per-expert validation-score reliability weighting: the objective
uses official training labels and row-excluding individual function predictions.
Two spaces are tested: signed affine extrapolation and nominal-spout simplexes.
No official score, query label, or test prediction is part of the solver.
"""
import joblib
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


class FunctionalMixture:
    def __init__(self,config,names):
        self.config=dict(config);self.names=list(names);self.epochs=0
        self.columns=[self.names.index(f'expert_{i:02d}_contrast') for i in range(19)]+[self.names.index('actual_baseline_contrast')]

    def design(self,x,parent):
        physical=x[:,self.columns]*parent[:,1,None]
        if self.config['geometry']=='signed_affine':return np.c_[physical,-physical]
        if self.config['geometry']=='simplex':return physical
        group=x[:,self.names.index('spout_no')]
        return np.column_stack([physical*(group==g)[:,None] for g in self.groups])

    def fit(self,x,y,parent):
        if self.config['geometry']=='spout_simplex':self.groups=np.unique(x[:,self.names.index('spout_no')])
        d=self.design(x,parent);n,k=d.shape;r=y[:,1]-parent[:,1]
        identity=sparse.eye(n,format='csr');dm=sparse.csr_matrix(d)
        a=sparse.vstack([sparse.hstack([dm,-identity]),sparse.hstack([-dm,-identity])],format='csr')
        if self.config['geometry']=='spout_simplex':
            constraints=np.zeros((len(self.groups),k))
            for j in range(len(self.groups)):constraints[j,j*20:(j+1)*20]=1
            budget=np.ones(len(self.groups))
        else:
            constraints=np.ones((1,k));budget=np.array([2. if self.config['geometry']=='signed_affine' else 1.])
        a=sparse.vstack([a,sparse.hstack([sparse.csr_matrix(constraints),sparse.csr_matrix((len(budget),n))])],format='csr')
        objective=np.r_[.05*np.abs(d).mean(0),np.full(n,1/n)]
        answer=linprog(objective,A_ub=a,b_ub=np.r_[r,-r,budget],bounds=(0,None),method='highs')
        if not answer.success:raise RuntimeError('LAD functional mixture solver failed: '+answer.message)
        self.weights=answer.x[:k];self.lower=float(y[:,1].min()*.25);self.upper=float(y[:,1].max()*4)
        self.solver_objective=float(answer.fun);self.epochs=1
        return self

    def predict(self,x,parent):
        pred=np.asarray(parent,float).copy()
        if self.epochs:pred[:,1]=np.clip(parent[:,1]+self.design(x,parent)@self.weights,self.lower,self.upper)
        return pred
    def save(self,path):joblib.dump(self.__dict__,path)
    @classmethod
    def load(cls,path):
        obj=cls.__new__(cls);obj.__dict__.update(joblib.load(path));return obj


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None and selection_y is not None:raise ValueError('Outer labels forbidden')
    if selected_settings is None and selection_y is None:raise ValueError('Internal selection required')
    if config['geometry'] not in ('signed_affine','simplex','spout_simplex'):raise ValueError('Unknown mixture geometry')
    model=FunctionalMixture(config,names);curves=[];callback()
    fixed=dict(selected_settings) if selected_settings is not None else {'epochs':0,'geometry':config['geometry']}
    if fixed['geometry']!=config['geometry']:raise ValueError('Frozen mixture differs')
    if selected_settings is None or fixed['epochs']:
        model.fit(x,y,parent);p=model.predict(qx,qparent)
        row={'iteration':1,'train_composition_oof_time_mae':float(abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
             'solver_objective':model.solver_objective,'geometry':config['geometry'],'weights':model.weights.tolist(),
             'training_teacher_scope':'row-excluding OOF; no deployment weights'}
        if selection_y is not None:
            row['internal_selection_time_mae']=float(abs(p[:,1]-selection_y[:,1]).mean())
            fixed['epochs']=int(row['internal_selection_time_mae']<float(abs(qparent[:,1]-selection_y[:,1]).mean()))
        curves.append(row)
    model.epochs=fixed['epochs'];callback()
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'selected_settings':fixed,'selected_iterations':fixed['epochs'],'curves':curves}
