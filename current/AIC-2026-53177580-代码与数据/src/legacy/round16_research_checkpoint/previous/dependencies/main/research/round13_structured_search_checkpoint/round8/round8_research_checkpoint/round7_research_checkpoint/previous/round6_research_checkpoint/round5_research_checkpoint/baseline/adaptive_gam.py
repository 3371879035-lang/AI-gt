"""Per-term smoothing selected by training-only generalized cross validation."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='2'
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
from scipy.linalg import solve,cho_factor,cho_solve
from scipy.optimize import minimize
from sklearn.preprocessing import SplineTransformer,StandardScaler
from threadpoolctl import threadpool_limits
from interaction_model import Shape

TIME=['hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp']
IRON=['air_volume','oxygen','pig','consumption','fuel_rate']

class AdaptiveGAM:
    def __init__(self,features=TIME,n=8,pair=5,knots='uniform',inflation=1.,interaction='tensor'):
        self.features=features;self.n=n;self.pair=pair;self.knots=knots;self.inflation=inflation;self.interaction=interaction
    def design(self,X,fit=False,y=None):
        blocks=[np.ones((len(X),1)),(X.spout_no.to_numpy()[:,None]==2).astype(float)]
        local_penalties=[]
        offset=2
        if fit:self.splines=[]
        for j,c in enumerate(self.features):
            if fit:self.splines.append(SplineTransformer(n_knots=self.n,degree=3,knots=self.knots,include_bias=True,extrapolation='linear').fit(X[[c]]))
            b=self.splines[j].transform(X[[c]])
            d=np.diff(np.eye(b.shape[1]),n=2,axis=0)
            blocks.append(b);local_penalties.append((offset,offset+b.shape[1],d.T@d));offset+=b.shape[1]
        if self.pair:
            if self.interaction=='shape':
                if fit:self.shape=Shape('tanhproduct').fit(X,y)
                b=self.shape.pair(self.shape.pc.transform(X[['coal_rate','all_quality']]),self.shape.p)
                blocks.append(b);local_penalties.append((offset,offset+1,np.eye(1)));offset+=1
            else:
                if fit:self.sc=StandardScaler().fit(X[['coal_rate','all_quality']]);self.ps=[]
                z=np.tanh(self.sc.transform(X[['coal_rate','all_quality']]))
                parts=[]
                for j in range(2):
                    if fit:self.ps.append(SplineTransformer(n_knots=self.pair,degree=3,include_bias=True,extrapolation='linear').fit(z[:,[j]]))
                    parts.append(self.ps[j].transform(z[:,[j]]))
                a,b=parts;m=a.shape[1]
                blocks.append((a[:,:,None]*b[:,None,:]).reshape(len(X),-1))
                dd=np.diff(np.eye(m),n=2,axis=0);pp=dd.T@dd
                local_penalties.extend([(offset,offset+m*m,np.kron(pp,np.eye(m))),(offset,offset+m*m,np.kron(np.eye(m),pp))]);offset+=m*m
        a=np.column_stack(blocks)
        if fit:
            self.penalties=[]
            for start,end,p in local_penalties:
                z=np.zeros((a.shape[1],a.shape[1]));z[start:end,start:end]=p;self.penalties.append(z)
        return a
    def fit(self,X,y):
        y=np.asarray(y);self.mean_=float(y.mean());yc=y-self.mean_
        a=self.design(X,True,y);g=a.T@a;b=a.T@yc;yy=yc@yc;n=len(y)
        tiny=np.eye(a.shape[1])*1e-7;tiny[0,0]=1e-9
        ps=np.stack(self.penalties)
        def evaluate(loglam,ret=False):
            reg=tiny+np.einsum('i,ijk->jk',np.exp(loglam),ps)
            cf=cho_factor(g+reg,lower=True,check_finite=False)
            coef=cho_solve(cf,b,check_finite=False)
            invg=cho_solve(cf,g,check_finite=False)
            df=np.trace(invg)
            rss=max(yy-2*b@coef+coef@g@coef,1e-14)
            objective=np.log(rss/n)-2*np.log(max(1e-4,1-self.inflation*df/n))
            if ret:return coef,df,float(objective)
            return objective
        opt=minimize(evaluate,np.zeros(len(ps)),method='L-BFGS-B',bounds=[(-9,15)]*len(ps),options={'maxiter':100,'ftol':1e-9,'eps':1e-3})
        self.optimizer_status_={"success":bool(opt.success),"message":str(opt.message),"iterations":int(opt.nit)}
        self.coef_,self.edf_,self.gcv_=evaluate(opt.x,True)
        self.lambdas_=np.exp(opt.x)
        return self
    def predict(self,X):return self.mean_+self.design(X)@self.coef_

class AdaptiveCoupled:
    def __init__(self,time_config=None,iron_config=None,beta=.38):
        self.time_config=time_config or {};self.iron_config=iron_config or {};self.beta=beta
    def fit(self,X,y):
        yy=np.log(np.asarray(y))
        self.tm=AdaptiveGAM(**self.time_config).fit(X,yy[:,1])
        self.im=AdaptiveGAM(features=IRON,pair=0,**self.iron_config).fit(X,yy[:,0]-self.beta*yy[:,1]);return self
    def predict(self,X):
        t=self.tm.predict(X);return np.column_stack([np.exp(self.im.predict(X)+self.beta*t),np.exp(t)])
