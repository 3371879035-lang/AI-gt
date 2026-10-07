# -*- coding: utf-8 -*-
"""特征分组消融实验 (时间顺序切分)"""
import numpy as np, pandas as pd, lightgbm as lgb
from baseline_v1 import load, OPC, BCC, wmape

def build_feats(tr, te, op, bc, groups):
    tr = tr.sort_values("reference_time").reset_index(drop=True)
    te = te.sort_values("reference_time").reset_index(drop=True).reset_index(drop=True)
    ref = np.sort(pd.concat([tr.reference_time, te.reference_time]).unique())
    X = pd.DataFrame(index=te.index)
    if "time" in groups:
        X["hour"]=te.reference_time.dt.hour; X["min"]=te.reference_time.dt.minute
        X["dow"]=te.reference_time.dt.dayofweek; X["doy"]=te.reference_time.dt.dayofyear
        X["spout_no"]=te.spout_no
        X["tod"]=X.hour*60+X["min"]
        pd_=te.reference_time.values
        prev=np.roll(ref,1)
        pi=np.clip(np.searchsorted(ref,pd_)-1,0,len(ref)-1)
        X["gap_prev"]=(pd_-ref[pi])/np.timedelta64(1,"m")
        for h in [3,6,12,24]:
            X[f"ntap{h}"]=[((ref>t-np.timedelta64(h,"h"))&(ref<=t)).sum() for t in pd_]
        # 前一日铁次数
        d=pd.Series(ref).dt.normalize()
        cnt=d.value_counts().sort_index()
        prevday=pd.Series(pd_).dt.normalize()-pd.Timedelta("1D")
        X["ntap_prevday"]=cnt.reindex(prevday.values).values
    # 最近开铁时刻序列(来自样本表)
    opi=op.set_index("clock")[OPC].resample("1h").mean().sort_index()
    if "op" in groups:
        b=(te.reference_time-pd.Timedelta("1h")).dt.floor("h")
        for w in [1,3,6,12,24,72]:
            r=opi.rolling(w,min_periods=max(1,w//2)).mean()
            r.columns=[f"op{w}_{c}" for c in OPC]
            X=pd.concat([X,r.reindex(b.values).set_index(te.index)],axis=1)
        # 铁次窗口内均值
        pi=np.clip(np.searchsorted(ref,te.reference_time.values)-1,0,len(ref)-1)
        rows=[]
        for t,p in zip(te.reference_time.values, ref[pi]):
            seg=opi.loc[(opi.index>=pd.Timestamp(p).floor("h"))&(opi.index<pd.Timestamp(t).floor("h"))]
            rows.append(seg.mean().values if len(seg) else np.full(len(OPC),np.nan))
        c=pd.DataFrame(np.vstack(rows),index=te.index,columns=[f"opcyc_{x}" for x in OPC]); X=pd.concat([X,c],axis=1)
        # 窗口内极值/斜率
        rows=[];rows2=[]
        for t,p in zip(te.reference_time.values, ref[pi]):
            seg=opi.loc[(opi.index>=pd.Timestamp(p).floor("h"))&(opi.index<pd.Timestamp(t).floor("h"))]
            if len(seg)>=2:
                rows.append((seg.iloc[-1]-seg.iloc[0]).values); rows2.append(seg.max().values-seg.min().values)
            else: rows.append(np.full(len(OPC),np.nan)); rows2.append(np.full(len(OPC),np.nan))
        X=pd.concat([X,pd.DataFrame(np.vstack(rows),index=te.index,columns=[f"opd_{x}" for x in OPC])],axis=1)
        X=pd.concat([X,pd.DataFrame(np.vstack(rows2),index=te.index,columns=[f"opr_{x}" for x in OPC])],axis=1)
    if "bc" in groups:
        bci=bc.groupby("cal_time")[BCC].mean().sort_index()
        last=bci.reindex(te.reference_time.values,method="ffill"); last.index=te.index
        X=pd.concat([X,last.add_prefix("bcL_")],axis=1)
        pos=bci.index.searchsorted(te.reference_time.values)
        X["bc_age"]=(te.reference_time.values-bci.index[np.clip(pos-1,0,len(bci)-1)].values)/np.timedelta64(1,"m")
        for w in ["3h","6h","12h","24h","72h"]:
            m=bci.rolling(w,min_periods=2).mean().reindex(te.reference_time.values,method="ffill"); m.index=te.index
            X=pd.concat([X,m.add_prefix(f"bc{w}_")],axis=1)
    if "lag" in groups:
        h=tr[["reference_time","tap_iron","tap_time_len","spout_no"]].sort_values("reference_time")
        hs=h.set_index("reference_time")
        for l in [1,2,3,5,10,20]:
            m=hs.shift(l).reindex(te.reference_time.values,method="ffill"); m.index=te.index
            X[f"lag{l}_iron"]=m.tap_iron.values; X[f"lag{l}_time"]=m.tap_time_len.values
        for sp in (1,2):
            msk=(te.spout_no==sp).values
            m=h[h.spout_no==sp].set_index("reference_time").shift(1).reindex(te.reference_time.values[msk],method="ffill")
            X.loc[msk,"sp_lag1_iron"]=m.tap_iron.values; X.loc[msk,"sp_lag1_time"]=m.tap_time_len.values
    if "level" in groups:
        h=tr.copy(); h["d"]=h.reference_time.dt.normalize()
        dly=h.groupby("d")[["tap_iron","tap_time_len"]].mean()
        for k in [1,3,7,14]:
            r=dly.rolling(k).mean().shift(1)
            m=r.reindex(te.reference_time.dt.normalize().values,method="ffill"); m.index=te.index
            X[f"daymean{k}_iron"]=m.tap_iron.values; X[f"daymean{k}_time"]=m.tap_time_len.values
        # 当日已发生铁次(t-1 时刻之前)的标签均值 -- 递归场景才可得, 这里作为上界参考
        X["nday_prev"]=te.reference_time.dt.normalize().map(dly.tap_iron.shift(1))
    return X

if __name__=="__main__":
    tr,ta,tb,tc,op,bc,hi=load()
    configs=[("time",),("time","op"),("time","bc"),("time","op","bc"),
             ("time","op","bc","lag"),("time","op","bc","level"),("time","op","bc","lag","level")]
    for cut in ["2024-10-01","2024-09-01"]:
        cut=pd.Timestamp(cut)
        trn=tr[tr.reference_time<cut].reset_index(drop=True); val=tr[tr.reference_time>=cut].reset_index(drop=True)
        print("="*70); print("训练<N 验证>=N  N=%s   train=%d valid=%d"%(cut.date(),len(trn),len(val)))
        y, yv = trn[["tap_iron","tap_time_len"]], val[["tap_iron","tap_time_len"]]
        wi0=wmape(yv.tap_iron.values,np.full(len(yv),trn.tap_iron.mean())); wt0=wmape(yv.tap_time_len.values,np.full(len(yv),trn.tap_time_len.mean()))
        print("  均值基线: iron %.4f time %.4f score %.2f"%(wi0,wt0,100*(1-.5*wi0-.5*wt0)))
        for g in configs:
            Xtr=build_feats(trn,trn,op,bc,list(g)); Xva=build_feats(trn,val,op,bc,list(g))
            ps=[]
            for tgt in ["tap_iron","tap_time_len"]:
                m=lgb.LGBMRegressor(objective="mae",n_estimators=500,learning_rate=0.03,num_leaves=15,
                                    min_child_samples=30,subsample=0.8,colsample_bytree=0.6,reg_lambda=1.0,verbose=-1,random_state=42)
                m.fit(Xtr,y[tgt]); ps.append(m.predict(Xva))
            wi=wmape(yv.tap_iron.values,ps[0]); wt=wmape(yv.tap_time_len.values,ps[1])
            print("  %-28s iron %.4f time %.4f score %.2f  (nfeat=%d)"%("+".join(g),wi,wt,100*(1-.5*wi-.5*wt),Xtr.shape[1]))
