# -*- coding: utf-8 -*-
"""Dream-RSI-lite 收尾: 用探索得到的全部模型做 L1 堆叠 -> 生成提交"""
import numpy as np, pandas as pd, warnings, pickle, os, zipfile, hashlib, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog
import dreamrsi_core as R
W=r'D:\AI+钢铁\work'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(R.TR+r'\train_samples.csv').merge(pd.read_csv(R.TR+r'\train_features.csv'),on='sample_id')
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(yI)
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
store=pickle.load(open(W+r'\dreamrsi_oof.pkl','rb'))
print('探索得到的模型数:',len(store))
PI=np.array([s['I'] for s in store]); PT=np.array([s['T'] for s in store])
cfgs=[s['cfg'] for s in store]
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def fit_l1(P,y):
    k,m=P.shape; c=np.r_[np.zeros(k+1),np.ones(m)]; Pn=P.T
    A=np.vstack([np.hstack([-Pn,-np.ones((m,1)),-np.eye(m)]),np.hstack([Pn,np.ones((m,1)),-np.eye(m)])])
    r=linprog(c,A_ub=A,b_ub=np.r_[-y,y],bounds=[(0,None)]*k+[(None,None)]+[(0,None)]*m,method='highs')
    return r.x[:k],r.x[k]
def cv_l1(P,y):
    out=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=1).split(y):
        w,b=fit_l1(P[:,tr],y[tr]); out[va]=P[:,va].T@w+b
    return out
sI=cv_l1(PI,yI); sT=cv_l1(PT,yT)
sc=100-50*(wm(yI,sI)+wm(yT,sT))
print('全部模型 L1 堆叠(交叉验证): iron %.5f time %.5f -> %.3f 分'%(wm(yI,sI),wm(yT,sT),sc))
print('  (现有最好提交 OOF 96.013)')
wI,bI=fit_l1(PI,yI); wT,bT=fit_l1(PT,yT)
sel=sorted(set(list(np.where(wI>1e-4)[0])+list(np.where(wT>1e-4)[0])))
print('  需要重训的模型数: %d'%len(sel))
for k in sel:
    print('    wI=%.3f wT=%.3f  %s'%(wI[k],wT[k],R.cfg_key(cfgs[k])[:80]))
np.savez(W+r'\dreamrsi_weights.npz',sel=np.array(sel),wI=wI,bI=bI,wT=wT,bT=bT)
# 重训选中的模型并预测测试集
print(); print('重训选中模型...(预计 15-25 分钟)')
t0=time.time()
F_cache={}
def feats(fs):
    if fs not in F_cache: F_cache[fs]=R.featset(fs)
    return F_cache[fs]
Ftest=R.featset('raw')  # 占位
Xe={}
tI=np.zeros((len(sel),len(e))); tT=np.zeros((len(sel),len(e)))
for j,k in enumerate(sel):
    c=cfgs[k]; F=feats(c.get('featset','raw'))
    E=R.featset(c.get('featset','raw'))
    dtest=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
    Ca=[x for x in R.C]  # 特征列
    Xe_=dtest[Ca].values.astype(float)
    if c.get('featset','raw')=='raw_phys':
        ii=R.i
        F_=[Xe_, (Xe_[:,ii['air_volume']]*Xe_[:,ii['air_speed']]**2).reshape(-1,1),
            (Xe_[:,ii['air_volume']]*Xe_[:,ii['air_speed']]).reshape(-1,1),
            (Xe_[:,ii['air_volume']]**2/np.maximum(Xe_[:,ii['total_press_diff']],1e-6)).reshape(-1,1),
            (Xe_[:,ii['oxygen']]/np.maximum(Xe_[:,ii['air_volume']],1e-6)).reshape(-1,1),
            (Xe_[:,ii['coal_rate']]/np.maximum(Xe_[:,ii['air_volume']],1e-6)).reshape(-1,1),
            (Xe_[:,ii['hot_air_temp']]*Xe_[:,ii['air_volume']]).reshape(-1,1),
            (Xe_[:,ii['furnace_top_temp_avg']]-Xe_[:,ii['furnace_throat_temp']]).reshape(-1,1),
            (Xe_[:,ii['lower_press_diff']]/np.maximum(Xe_[:,ii['total_press_diff']],1e-6)).reshape(-1,1),
            (Xe_[:,ii['upper_press_diff']]/np.maximum(Xe_[:,ii['total_press_diff']],1e-6)).reshape(-1,1)]
        Xe_=np.hstack(F_)
    elif c.get('featset')=='raw_log':
        Xe_=np.hstack([Xe_, np.log(np.clip(Xe_,1e-6,None))])
    tr_=c.get('target','id')
    pi=np.zeros(len(Xe_)); pt=np.zeros(len(Xe_))
    seeds=[0,1] if c['model'].startswith('cat') else [0]
    for s in seeds:
        yi_tr=np.log(yI) if tr_=='log' else yI; yt_tr=np.log(yT) if tr_=='log' else yT
        m=R.build(c,seed=s).fit(F,yi_tr); q=m.predict(Xe_); pi+= (np.exp(q) if tr_=='log' else q)/len(seeds)
        m=R.build(c,seed=s).fit(F,yt_tr); q=m.predict(Xe_); pt+= (np.exp(q) if tr_=='log' else q)/len(seeds)
    tI[j]=pi; tT[j]=pt
    print('  [%2d/%2d] %-46s done %.0fs'%(j+1,len(sel),R.cfg_key(c)[:46],time.time()-t0),flush=True)
pI=np.maximum(tI.T@wI[sel]+bI,1.0); pT=np.maximum(tT.T@wT[sel]+bT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
csv=TE+r'\result_dreamrsi.csv'; out.to_csv(csv,index=False,encoding='utf-8')
zp=r'D:\AI+钢铁\submit_dreamrsi.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(csv,'result.csv'); zz.close()
print(); print('已写 %s | %s (%d bytes)'%(csv,zp,os.path.getsize(zp)))
print('编号一致:',list(out.sample_id)==list(tpl.sample_id),'| 全正:',bool((out[['pred_tap_iron','pred_tap_time_len']]>0).all().all()))
print(out.describe().T.round(2).to_string())
print('sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest()[:32])
