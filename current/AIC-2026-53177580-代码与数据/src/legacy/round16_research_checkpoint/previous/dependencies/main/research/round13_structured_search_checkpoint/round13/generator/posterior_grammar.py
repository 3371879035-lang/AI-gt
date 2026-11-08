"""Collapsed finite-structure Bayesian conditional generator.

Every scale assignment is a small Gaussian linear model. A common Zellner
g-prior and the usual intercept/variance reference prior give comparable
integrated weights; all structures have the same number of coefficients.
Prediction averages latent log responses and collapses into one dictionary
coefficient vector. This is exact averaging of the chosen finite grammar,
not a claim about all possible nonlinear structures.
"""
from itertools import product
import numpy as np
from scipy.special import erf,logsumexp


def function(q,kind):
    if kind=='tanh':return np.tanh(q)
    if kind=='erf':return erf(q)
    if kind=='atan':return np.arctan(q)
    if kind=='relu':return np.maximum(q,0.)
    if kind=='sin':return np.sin(q)
    raise ValueError(kind)


class PosteriorGrammar:
    def __init__(self,grid=.2,radius=2,offset=False,g_multiplier=1000.):
        self.grid=grid;self.radius=radius;self.offset=offset;self.g_multiplier=g_multiplier

    def design(self,X):
        a=X[self.columns].to_numpy();z=(a-self.center)/self.scale
        blocks=[np.ones((len(X),1)),(X.spout_no.to_numpy()==2).astype(float)[:,None]]
        for j,kind in enumerate(self.kinds):
            blocks.append(function(z[:,[j]]*self.options[j][None,:],kind))
        if self.target=='time':
            q=z[:,-2]*z[:,-1]
            blocks.append(np.tanh(q[:,None]*self.options[-1][None,:]))
        return np.column_stack(blocks)

    def fit(self,X,y,reference,context,training_offset=None):
        self.target=reference.target;self.kinds=list(reference.kinds)
        self.columns=list(reference.features)+(['coal_rate','all_quality'] if self.target=='time' else [])
        full=context[self.columns].to_numpy();self.center=np.median(full,axis=0);self.scale=full.std(0)
        width=np.exp(reference.p[1:2*len(self.kinds):2])*self.scale[:len(self.kinds)]/reference.std[:len(self.kinds)]
        self.options=[]
        for j,kind in enumerate(self.kinds):
            anchor=max(self.grid,round(width[j]/self.grid)*self.grid)
            self.options.append(np.array([1.]) if kind=='relu' else np.unique(np.maximum(self.grid,anchor+self.grid*np.arange(-self.radius,self.radius+1))))
        if self.target=='time':
            value=np.exp(reference.p[2*len(self.kinds)])*np.prod(self.scale[-2:]/reference.std[-2:]);anchor=max(self.grid,round(value/self.grid)*self.grid)
            self.options.append(np.unique(np.maximum(self.grid,anchor+self.grid*np.arange(-self.radius,self.radius+1))))
        y=np.asarray(y,dtype=float).copy()
        if self.offset:
            y-=np.asarray(training_offset)-reference.predict(X)
        a=self.design(X);mean=a.mean(0);ym=float(y.mean());ac=a-mean;yc=y-ym
        gram=ac.T@ac;rhs=ac.T@yc;yty=float(yc@yc)
        groups=[];start=2
        for values in self.options:groups.append(list(range(start,start+len(values))));start+=len(values)
        assignments=np.array(list(product(*groups)),dtype=int)
        indices=np.column_stack([np.ones(len(assignments),dtype=int),assignments])
        g=gram[indices[:,:,None],indices[:,None,:]];r=rhs[indices]
        c=np.linalg.solve(g,r[...,None])[...,0]
        explained=np.sum(c*r,axis=1);rss=yty-explained
        # Identical six-dimensional g-priors make normalizing determinant
        # factors equal after integrating amplitudes. g-prior is basis invariant.
        self.g_value=float(len(y)*self.g_multiplier);self.shrink=self.g_value/(1+self.g_value)
        self.log_evidence=-.5*(len(y)-1)*np.log(yty-self.shrink*explained)
        self.log_evidence-=self.log_evidence.max()
        self.component_coefficients=self.shrink*c
        self.component_intercepts=ym-np.sum(mean[indices]*self.component_coefficients,axis=1)
        self.indices=indices;self.dictionary_size=a.shape[1];self.rss=rss
        self.mean=mean;self.response_mean=ym
        self.aggregate={};self.diagnostics=dict(target=self.target,grid=self.grid,offset=self.offset,structures=len(indices),center=self.center.tolist(),scale=self.scale.tolist(),options=[v.tolist() for v in self.options],minimum_rss=float(rss.min()),map_scales=[float(self.options[j][list(group).index(assignments[np.argmin(rss),j])]) for j,group in enumerate(groups)],g=self.g_value,context_rows=len(context),posterior={})
        self.assignments=assignments;self.groups=groups
        return self

    def collapse(self,temperature=1.):
        key=str(temperature)
        if key in self.aggregate:return self.aggregate[key]
        if temperature==0:
            w=np.zeros(len(self.rss));w[np.argmin(self.rss)]=1.
        else:
            logw=self.log_evidence/temperature;w=np.exp(logw-logsumexp(logw))
        coef=np.zeros(self.dictionary_size);coef[0]=w@self.component_intercepts
        for j in range(self.indices.shape[1]):
            np.add.at(coef,self.indices[:,j],w*self.component_coefficients[:,j])
        nz=w>0;entropy=float(-np.sum(w[nz]*np.log(w[nz])))
        self.aggregate[key]=coef
        self.diagnostics['posterior'][key]=dict(entropy=entropy,effective_structures=float(np.exp(entropy)),max_probability=float(w.max()),expected_scales=[float(sum(self.options[j][list(group).index(index)]*mass for index,mass in zip(self.assignments[:,j],w))) for j,group in enumerate(self.groups)])
        return coef

    def predict(self,X,temperature=1.):return self.design(X)@self.collapse(temperature)
