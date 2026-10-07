from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# add genes
t=t.replace(''' "feat":["all","top12"],''',''' "feat":["all","top12"],
 "ftrans":["none","log1p","sqrt","rank","power2"],
 "spoutnorm":[0,1],''')
# apply transforms right after standardisation (features are standardised there)
old='''    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-9
    Xs=(X-mu)/sd; Xqs=(Xq-mu)/sd'''
new='''    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-9
    Xs=(X-mu)/sd; Xqs=(Xq-mu)/sd
    ft=cfg.get("ftrans","none")
    if ft!="none":
        if ft=="log1p": f=lambda z: np.log1p(np.abs(z))*np.sign(z)
        elif ft=="sqrt": f=lambda z: np.sqrt(np.abs(z))*np.sign(z)
        elif ft=="rank":
            def f(z):
                r=np.argsort(np.argsort(z,axis=0),axis=0).astype(np.float32)
                return r/(len(z)-1)-0.5
        elif ft=="power2": f=lambda z: z*z
        else: f=lambda z: z
        Xs=f(Xs); Xqs=f(Xqs)
        # re-standardise after transform
        mu2=Xs.mean(0,keepdims=True); sd2=Xs.std(0,keepdims=True)+1e-9
        Xs=(Xs-mu2)/sd2; Xqs=(Xqs-mu2)/sd2
    if int(cfg.get("spoutnorm",0))==1 and Xs.shape[1]>=1:
        # normalise every feature within the spout column (last feature is spout_no in the raw frame order)
        sp=Xs[:,-1]
        grp=np.round(sp).astype(int)
        for g in np.unique(grp):
            m_=grp==g
            if m_.sum()>5:
                Xs[m_]=(Xs[m_]-Xs[m_].mean(0))/(Xs[m_].std(0)+1e-9)'''
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("v6 genes added: ftrans + spoutnorm")