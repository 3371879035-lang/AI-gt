import numpy as np, pandas as pd, lightgbm as lgb
from baseline_v1 import load, wmape
from ablation import build_feats
tr,ta,tb,tc,op,bc,hi=load()
groups=["time","op","bc","lag","level"]
for cut in [pd.Timestamp("2024-10-01"),pd.Timestamp("2024-09-01")]:
    trn=tr[tr.reference_time<cut].reset_index(drop=True); val=tr[tr.reference_time>=cut].reset_index(drop=True)
    Xtr=build_feats(trn,trn,op,bc,groups); Xva=build_feats(trn,val,op,bc,groups)
    y=trn[["tap_iron","tap_time_len"]]; yv=val[["tap_iron","tap_time_len"]]
    print("="*60); print("cut=%s"%cut.date())
    w=np.exp(-(cut-trn.reference_time).dt.days/60.0).values
    for name,kw,sw in [("base",{},None),("recency60",{},w),("short120",{},(trn.reference_time>=cut-pd.Timedelta(days=120)).values.astype(float)),
                       ("log",{},None)]:
        ps=[]
        for tgt in ["tap_iron","tap_time_len"]:
            m=lgb.LGBMRegressor(objective="mae",n_estimators=500,learning_rate=0.03,num_leaves=15,min_child_samples=30,
                                subsample=0.8,colsample_bytree=0.6,reg_lambda=1.0,verbose=-1,random_state=42)
            if sw is None: m.fit(Xtr,y[tgt])
            else: m.fit(Xtr,y[tgt],sample_weight=sw)
            ps.append(m.predict(Xva))
        wi=wmape(yv.tap_iron.values,ps[0]); wt=wmape(yv.tap_time_len.values,ps[1])
        print("  %-10s iron %.4f time %.4f score %.2f"%(name,wi,wt,100*(1-.5*wi-.5*wt)))
    # 乘性校准(训练集内部拟合 k)
    ps_tr=[]
    for tgt in ["tap_iron","tap_time_len"]:
        m=lgb.LGBMRegressor(objective="mae",n_estimators=500,learning_rate=0.03,num_leaves=15,min_child_samples=30,
                            subsample=0.8,colsample_bytree=0.6,reg_lambda=1.0,verbose=-1,random_state=42).fit(Xtr,y[tgt])
        ps_tr.append((m,m.predict(Xtr),m.predict(Xva)))
    for j,tgt in enumerate(["tap_iron","tap_time_len"]):
        m,ptr,pva=ps_tr[j]
        ks=np.linspace(0.9,1.12,45)
        best=min(ks,key=lambda k: wmape(y[tgt].values,ptr*k))
        print("  %s 训练集最优乘性系数 k=%.3f  -> 验证 WMAPE %.4f (k=1 时 %.4f)"%(tgt,best,wmape(yv[tgt].values,pva*best),wmape(yv[tgt].values,pva)))
