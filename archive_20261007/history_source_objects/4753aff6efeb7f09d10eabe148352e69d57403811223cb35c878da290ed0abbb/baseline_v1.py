# -*- coding: utf-8 -*-
"""探索性特征工程 + 基线验证 (v2)"""
import numpy as np, pandas as pd

ROOT = r"D:\AI+钢铁\初赛数据集"
OPC = ["air_volume","cold_air_press","hot_air_press","oxygen","hot_air_temp","coal_rate","humidity",
       "gas_rate","furnace_top_press","upper_press_diff","lower_press_diff","total_press_diff",
       "air_press_ratio","furnace_top_temp_avg","air_speed","furnace_throat_temp"]
BCC = ["pig","all_quality","consumption","fuel_rate","coke_rate"]

def load():
    tr = pd.read_csv(ROOT + r"\train\train_samples.csv", parse_dates=["reference_time"])
    ta = pd.read_csv(ROOT + r"\test\test_a_samples.csv", parse_dates=["reference_time"])
    tb = pd.read_csv(ROOT + r"\test\test_b_samples.csv", parse_dates=["reference_time"])
    tc = pd.read_csv(ROOT + r"\test\test_c_samples.csv", parse_dates=["reference_time"])
    op = pd.read_csv(ROOT + r"\train\operation_hourly.csv", parse_dates=["clock"])
    bc = pd.read_csv(ROOT + r"\train\burden_change.csv", parse_dates=["cal_time"])
    hi = pd.read_csv(ROOT + r"\train\tap_history_train.csv", parse_dates=["reference_time","tap_end_time"])
    return tr, ta, tb, tc, op, bc, hi

def build(tr, te, op, bc, use_true_lag=True, known_history=None):
    tr = tr.sort_values("reference_time").reset_index(drop=True)
    te = te.sort_values("reference_time").reset_index(drop=True)
    te = te.reset_index(drop=True)

    X = pd.DataFrame(index=te.index)
    X["hour"] = te.reference_time.dt.hour.astype(float)
    X["minute"] = te.reference_time.dt.minute.astype(float)
    X["dow"] = te.reference_time.dt.dayofweek.astype(float)
    X["doy"] = te.reference_time.dt.dayofyear.astype(float)
    X["spout_no"] = te.spout_no.astype(float)
    X["tod_min"] = X["hour"]*60 + X["minute"]

    # ---- 铁次序列时间特征: 使用全部样本的开铁时刻(不含标签, 测试期合法) ----
    alls = pd.concat([tr[["reference_time"]], te[["reference_time"]]]).drop_duplicates().sort_values("reference_time").reset_index(drop=True)
    ref = alls.reference_time.values
    X["gap_prev"] = (te.reference_time.values - np.roll(ref,1)[np.searchsorted(ref, te.reference_time.values)]) / np.timedelta64(1,"m")
    for h in [6,12,24]:
        X[f"n_tap_{h}h"] = [((ref > t - np.timedelta64(h,"h")) & (ref <= t)).sum() for t in te.reference_time.values]

    # ---- 过程特征: 最后一个完整小时 + 多尺度滚动均值 ----
    opi = op.set_index("clock")[OPC].sort_index()
    hourly = opi.resample("1h").mean()
    base_idx = (te.reference_time - pd.Timedelta("1h")).dt.floor("h")
    for w in [1,3,6,12,24,72]:
        r = hourly.rolling(w, min_periods=max(1,w//2)).mean()
        r.columns = [f"op{w}_{c}" for c in r.columns]
        X = pd.concat([X, r.reindex(base_idx.values).set_index(te.index)], axis=1)
    # 上一铁次窗口 [prev_ref_hour, ref_hour) 的过程均值
    prev_ref = pd.Series(np.roll(ref,1), index=ref)[te.reference_time.values].values
    rows=[]
    for t,p in zip(te.reference_time.values, prev_ref):
        t0 = pd.Timestamp(t).floor("h")
        try: p0 = pd.Timestamp(p).floor("h")
        except Exception: p0 = t0
        if not np.isfinite(p0.value if hasattr(p0,'value') else np.nan) if False else False: pass
        seg = hourly.loc[(hourly.index>=p0)&(hourly.index<t0)]
        rows.append(seg.mean().values if len(seg) else np.full(len(OPC), np.nan))
    cyc = pd.DataFrame(np.vstack(rows), index=te.index, columns=[f"opcyc_{c}" for c in OPC])
    X = pd.concat([X, cyc], axis=1)

    # ---- 变料特征 ----
    bci = bc.groupby("cal_time")[BCC].mean().sort_index()
    last = bci.reindex(te.reference_time.values, method="ffill")
    last.index = te.index; last.columns=[f"bcL_{c}" for c in BCC]
    X = pd.concat([X,last],axis=1)
    pos = bci.index.searchsorted(te.reference_time.values)
    X["bc_age_min"] = (te.reference_time.values - bci.index[np.clip(pos-1,0,len(bci)-1)].values)/np.timedelta64(1,"m")
    for w in ["3h","6h","12h","24h","72h"]:
        m = bci.rolling(w, min_periods=2).mean().reindex(te.reference_time.values, method="ffill")
        m.index = te.index; m.columns=[f"bc{w}_{c}" for c in BCC]
        X = pd.concat([X,m],axis=1)
    # 上一铁次窗口内的变料事件
    seg_stats=[]
    for t,p in zip(te.reference_time.values, prev_ref):
        tt = pd.Timestamp(t)
        try: pp = pd.Timestamp(p)
        except Exception: pp = tt
        seg = bci.loc[(bci.index>=pp)&(bci.index<tt)]
        if len(seg): seg_stats.append(list(seg.mean().values)+[len(seg), (tt-seg.index.max()).total_seconds()/60])
        else: seg_stats.append([np.nan]*len(BCC)+[0,np.nan])
    cst = pd.DataFrame(seg_stats, index=te.index, columns=[f"bccyc_{c}" for c in BCC]+["bccyc_n","bccyc_age"])
    X = pd.concat([X,cst],axis=1)

    # ---- 历史实绩 lag ----
    if use_true_lag:
        src = known_history if known_history is not None else tr
        h = src[["reference_time","tap_iron","tap_time_len","spout_no"]].copy().sort_values("reference_time")
        hs = h.set_index("reference_time")
        for lag in [1,2,3,5,10]:
            m = hs.shift(lag).reindex(te.reference_time.values, method="ffill")
            m.index=te.index
            X[f"lag{lag}_iron"]=m.tap_iron.values; X[f"lag{lag}_time"]=m.tap_time_len.values
        # 同铁口最近一次
        for sp in (1,2):
            msk = (te.spout_no==sp).values
            m = h[h.spout_no==sp].set_index("reference_time").shift(1).reindex(te.reference_time.values[msk], method="ffill")
            X.loc[msk,"sp_lag1_iron"]=m.tap_iron.values; X.loc[msk,"sp_lag1_time"]=m.tap_time_len.values
    return X

def wmape(a,p): return np.abs(a-p).sum()/np.abs(a).sum()

if __name__=="__main__":
    import lightgbm as lgb
    tr,ta,tb,tc,op,bc,hi = load()
    cut = pd.Timestamp("2024-10-01")
    trn, val = tr[tr.reference_time<cut].reset_index(drop=True), tr[tr.reference_time>=cut].reset_index(drop=True)
    Xtr = build(trn, trn, op, bc, True)
    Xva = build(trn, val, op, bc, True)
    print("特征矩阵:", Xtr.shape)
    y, yv = trn[["tap_iron","tap_time_len"]], val[["tap_iron","tap_time_len"]]
    for tgt in ["tap_iron","tap_time_len"]:
        m = lgb.LGBMRegressor(objective="mae", n_estimators=600, learning_rate=0.03, num_leaves=15,
                              min_child_samples=40, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1)
        m.fit(Xtr,y[tgt]); p=m.predict(Xva)
        print(f"{tgt}: WMAPE={wmape(yv[tgt].values,p):.4f}")
        if tgt=="tap_iron":
            imp = pd.Series(m.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
            print(imp.head(15).to_string())
    # 基线
    print("均值基线  iron:%.4f time:%.4f"%(wmape(yv.tap_iron.values,np.full(len(yv),trn.tap_iron.mean())), wmape(yv.tap_time_len.values,np.full(len(yv),trn.tap_time_len.mean()))))
    # 无真值lag版本
    Xtr2 = build(trn,trn,op,bc,False); Xva2 = build(trn,val,op,bc,False)
    ps=[]
    for tgt in ["tap_iron","tap_time_len"]:
        m = lgb.LGBMRegressor(objective="mae", n_estimators=600, learning_rate=0.03, num_leaves=15,
                              min_child_samples=40, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1)
        m.fit(Xtr2,y[tgt]); ps.append(m.predict(Xva2))
    wi=wmape(yv.tap_iron.values,ps[0]); wt=wmape(yv.tap_time_len.values,ps[1])
    print("无真值lag: WMAPE_iron=%.4f WMAPE_time=%.4f Score=%.2f"%(wi,wt,100*(1-.5*wi-.5*wt)))


