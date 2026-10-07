"""Explicit candidate recipes, not replications of entire named RSI frameworks."""
from __future__ import annotations
from core import *
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures
from scipy.optimize import minimize

class Candidate:
    def __init__(self,spec,anchor):self.spec=dict(spec);self.anchor=anchor
    def fit(self,D,inner=None):
        s=self.spec;family=s['family'];self.cols=UC
        X=D[UC].to_numpy(float);yi=np.log(D.tap_iron.to_numpy(float));yt=np.log(D.tap_time_len.to_numpy(float))
        seeds=s.get('seeds',SEEDS);params={**DIRECT,**s.get('params',{})}
        self.target=s.get('target',0)
        if family=='latent':
            t=self.target;logother=yt if t==0 else yi
            self.center=float(logother.mean()) if s.get('a',0) else 0.
            l=logother-self.center;z=(yi if t==0 else yt)-s['c']*l-s.get('a',0.)*l*l
            self.main=None
            if s.get('smooth_main',False):self.main=SplineMain(mode='pre',alpha=10.).fit(X,z);z=z-self.main.predict(X)
            self.model=CatEnsemble(params,seeds).fit(X,z)
        elif family=='joint':
            self.kind=s.get('kind','log');Y=np.c_[yi,yt] if self.kind!='raw' else D[['tap_iron','tap_time_len']].to_numpy(float)
            if self.kind=='latent':Y[:,0]-=.35*Y[:,1]
            self.mu=Y.mean(axis=0);self.sd=Y.std(axis=0)
            self.model=CatEnsemble({**params,'loss_function':'MultiRMSE'},seeds).fit(X,(Y-self.mu)/self.sd)
        elif family=='smooth':
            t=self.target;self.cols=IC if t==0 else TC;X=D[self.cols].to_numpy(float);y=yi if t==0 else yt
            self.scaler=StandardScaler().fit(X);Xs=self.scaler.transform(X)
            self.main=(self.anchor.iron[1] if t==0 else self.anchor.time[1]) if s.get('residual',True) else None
            self.intercept=float(y.mean()) if self.main is None else 0.
            yy=y-(self.main.predict(X) if self.main else self.intercept)
            learner=s.get('learner','krr')
            if learner=='krr':self.model=KernelRidge(alpha=s['alpha'],kernel='rbf',gamma=s['gamma'])
            elif learner=='svr':self.model=SVR(C=s['C'],epsilon=s['epsilon'],gamma=s['gamma'])
            else:self.model=make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=s['alpha']))
            self.model.fit(Xs,yy)
        elif family in ['stack','stack_nonlinear','correction','gate']:
            if inner is None:raise ValueError('nested OOF predictions required')
            oof=np.asarray(inner['V7A']);o3=np.asarray(inner['V3'])
            if oof.shape!=(len(D),2) or not np.isfinite(oof).all():raise ValueError('bad OOF data')
            if family=='stack':
                other=1-self.target;X=np.c_[X,np.log(oof[:,other])]
                self.model=CatEnsemble(params,seeds).fit(X,yi if self.target==0 else yt)
            elif family=='stack_nonlinear':
                other=1-self.target;l=np.log(oof[:,other])[:,None];y=yi if self.target==0 else yt
                self.g=make_pipeline(SplineTransformer(n_knots=4,degree=3,include_bias=False),StandardScaler(),Ridge(alpha=30.)).fit(l,y)
                self.model=CatEnsemble(params,seeds).fit(X,y-self.g.predict(l))
            elif family=='correction':
                B=np.c_[np.log(oof),D.spout_no.to_numpy(float)]
                self.model=make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=s['alpha'])).fit(B,np.c_[yi,yt]-np.log(oof))
            else:
                B=np.c_[np.log(oof),D.spout_no.to_numpy(float)]
                self.gscale=StandardScaler().fit(B);B=np.c_[np.ones(len(B)),self.gscale.transform(B)]
                left=o3[:,0];right=2*oof[:,0]-left;delta=right-left;y=np.exp(yi);den=y.sum();reg=s['reg']
                def loss(theta):
                    tanh=np.tanh(B@theta);w=.5+.25*tanh;err=y-(left+w*delta)
                    val=np.abs(err).sum()/den+reg*np.sum(theta**2)
                    grad=B.T@(-np.sign(err)*delta*.25*(1-tanh**2))/den+2*reg*theta
                    return val,grad
                opt=minimize(loss,np.zeros(B.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300})
                self.theta=opt.x;self.optimizer={'success':bool(opt.success),'message':str(opt.message)}
        else:raise ValueError(f'unknown family {family}')
        return self
    def raw(self,D,base=None):
        s=self.spec;family=s['family'];base=base or self.anchor.predict_all(D);anc=base['V7A'];X=D[UC].to_numpy(float)
        if family=='latent':
            z=self.model.predict(X)
            if self.main is not None:z+=self.main.predict(X)
            return reconstruct_latent(z,anc[:,1-self.target],s['c'],s.get('a',0.),self.center)
        if family=='joint':
            values=self.model.logpreds(X)*self.sd+self.mu
            if self.kind=='latent':values[:,:,0]+=.35*values[:,:,1]
            return values.mean(axis=0) if self.kind=='raw' else np.exp(values).mean(axis=0)
        if family=='smooth':
            X=D[self.cols].to_numpy(float)
            offset=self.main.predict(X) if self.main else self.intercept
            return np.exp(offset+self.model.predict(self.scaler.transform(X)))
        if family=='stack':return self.model.expmean(np.c_[X,np.log(anc[:,1-self.target])])
        if family=='stack_nonlinear':return self.model.expmean(X,self.g.predict(np.log(anc[:,1-self.target])[:,None]))
        if family=='correction':
            B=np.c_[np.log(anc),D.spout_no.to_numpy(float)]
            return anc*np.exp(self.model.predict(B))
        if family=='gate':
            B=np.c_[np.log(anc),D.spout_no.to_numpy(float)];B=np.c_[np.ones(len(B)),self.gscale.transform(B)]
            w=.5+.25*np.tanh(B@self.theta);left=base['V3'][:,0];right=2*anc[:,0]-left
            return left+w*(right-left)
        raise ValueError(family)
    def predict(self,D,weight=None,base=None):
        base=base or self.anchor.predict_all(D);s=self.spec;weight=s.get('weight',.5) if weight is None else weight
        out=base['V7A'].copy();raw=self.raw(D,base)
        if s['family']=='latent' and self.target==0:
            # Keep the V3 ancestry fixed so c=.35,w=.5 is exactly the V7A recipe.
            out[:,0]=(1-weight)*base['V3'][:,0]+weight*raw
        elif self.target=='both':out=(1-weight)*out+weight*raw
        else:out[:,self.target]=(1-weight)*out[:,self.target]+weight*raw
        if not np.isfinite(out).all() or (out<0).any():raise ValueError('invalid prediction')
        return out

def specs():
    out=[]
    def add(name,**kw):out.append({'name':name,**kw})
    for c in [.15,.25,.35,.5,.65]:
        add(f'latent_I_c{c:g}',family='latent',target=0,c=c,weights=[.5,.75])
    for a in [-.4,-.15,.15,.4]:
        add(f'nonlinear_I_a{a:g}',family='latent',target=0,c=.35,a=a,weights=[.5])
    for d in [3,5]:
        add(f'latent_I_depth{d}',family='latent',target=0,c=.35,params={'depth':d},weights=[.5])
    add('latent_I_spline',family='latent',target=0,c=.35,smooth_main=True,params=RES3,weights=[.5])
    for c in [.15,.35,.55]:add(f'reverse_T_c{c:g}',family='latent',target=1,c=c,weights=[.25,.5])
    for kind in ['log','raw','latent']:
        for d in [3,4,5]:add(f'joint_{kind}_d{d}',family='joint',kind=kind,target='both',params={'depth':d},weights=[.15,.35,.6])
    for target in [0,1]:
        for gamma in [.008,.03,.1]:
            for alpha in [.003,.03,.3]:
                add(f'krr_{target}_g{gamma:g}_a{alpha:g}',family='smooth',target=target,gamma=gamma,alpha=alpha,weights=[.25,.5,1.])
        for gamma in [.03,.1]:
            add(f'svr_{target}_g{gamma:g}',family='smooth',learner='svr',target=target,gamma=gamma,C=1.,epsilon=.015,weights=[.5])
        for alpha in [10.,100.]:
            add(f'poly_{target}_a{alpha:g}',family='smooth',learner='poly',target=target,alpha=alpha,residual=False,weights=[.25,.5])
        for d in [3,4]:add(f'oof_stack_{target}_d{d}',family='stack',target=target,params={'depth':d},weights=[.25,.5])
        add(f'oof_nonlinear_{target}',family='stack_nonlinear',target=target,weights=[.25,.5])
    for alpha in [10.,100.]:add(f'oof_correction_a{alpha:g}',family='correction',target='both',alpha=alpha,weights=[.5,1.])
    for reg in [.0001,.001,.01]:add(f'oof_gate_r{reg:g}',family='gate',target=0,reg=reg,weights=[1.])
    return out
