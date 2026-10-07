# -*- coding: utf-8 -*-
"""最终融合: 探索发现的最优配置(重算OOF+测试预测) + 原有24模型 -> L1堆叠 -> 提交"""
import numpy as np, pandas as pd, warnings, json, time, os, zipfile, hashlib, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from scipy.optimize import linprog
import dreamrsi_core as R
W=r'D:\AI+钢铁\work'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(R.TR+r'\train_samples.csv').merge(pd.read_csv(R.TR+r'\train_features.csv'),on='sample_id')
tpl=pd.read_csv(TE+r'\result_template(1).csv')
e=tpl[['sample_id']].merge(pd.read_csv(TE+r'\test_samples(1).csv'),on='sample_id').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(yI)
Xe_all=e[R.C].values.astype(float)
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def feats_test(fs):
    ii=R.i
    if fs=='raw': return Xe_all
    if fs=='raw_phys':
        return np.hstack([Xe_all,(Xe_all[:,ii['air_volume']]*Xe_all[:,ii['air_speed']]**2).reshape(-1,1),
            (Xe_all[:,ii['air_volume']]*Xe_all[:,ii['air_speed']]).reshape(-1,1),
            (Xe_all[:,ii['air_volume']]**2/np.maximum(Xe_all[:,ii['total_press_diff']],1e-6)).reshape(-1,1),
            (Xe_all[:,ii['oxygen']]/np.maximum(Xe_all[:,ii['air_volume']],1e-6)).reshape(-1,1),
            (Xe_all[:,ii['coal_rate']]/np.maximum(Xe_all[:,ii['air_volume']],1e-6)).reshape(-1,1),
            (Xe_all[:,ii['hot_air_temp']]*Xe_all[:,ii['air_volume']]).reshape(-1,1),
            (Xe_all[:,ii['furnace_top_temp_avg']]-Xe_all[:,ii['furnace_throat_temp']]).reshape(-1,1),
            (Xe_all[:,ii['lower_press_diff']]/np.maximum(Xe_all[:,ii['total_press_diff']],1e-6)).reshape(-1,1),
            (Xe_all[:,ii['upper_press_diff']]/np.maximum(Xe_all[:,ii['total_press_diff']],1e-6)).reshape(-1,1)])
    if fs=='raw_log': return np.hstack([Xe_all,np.log(np.clip(Xe_all,1e-6,None))])
    raise ValueError(fs)
# ---- 1) 从DB选出要并入的配置 ----
rows=[json.loads(l) for l in open(W+r'\experiment_db.jsonl',encoding='utf-8') if l.strip()]
best={}
for r in sorted(rows,key=lambda z:-z['score']):
    c=r['config']; k=(c['model'],c.get('featset','raw'),c.get('target','id'),R.cfg_key(c.get('params',{})))
    if k in best: continue
    best[k]=r
picks=[]
seen_fs={}
for k,r in sorted(best.items(),key=lambda kv:-kv[1]['score']):
    fs=k[1]
    if seen_fs.get(fs,0)>=2: continue   # 每个特征集最多取2个
    picks.append(r); seen_fs[fs]=seen_fs.get(fs,0)+1
    if len(picks)>=4: break
print('并入的探索配置:')
for r in picks: print('  %-6s %-9s %-8s %-4s score %.3f  %s'%(r['exp_id'],r['config']['model'],r['config'].get('featset','raw'),r['config'].get('target','id'),r['score'],json.dumps(r['config'].get('params',{}),ensure_ascii=False)[:50]))
# ---- 2) 计算这些配置的OOF + 测试预测 ----
t0=time.time(); PI=[]; PT=[]; TI=[]; TT=[]; names=[]
for r in picks:
    c=r['config']; F=R.featset(c.get('featset','raw')); Ft=feats_test(c.get('featset','raw')); tr_=c.get('target','id')
    oI=np.zeros(n); oT=np.zeros(n)
    for tr,va in KFold(5,shuffle=True,random_state=0).split(F):
        yi=np.log(yI[tr]) if tr_=='log' else yI[tr]; yt=np.log(yT[tr]) if tr_=='log' else yT[tr]
        q=R.build(c,seed=0).fit(F[tr],yi).predict(F[va]); oI[va]=np.exp(q) if tr_=='log' else q
        q=R.build(c,seed=0).fit(F[tr],yt).predict(F[va]); oT[va]=np.exp(q) if tr_=='log' else q
    pi=np.zeros(len(Ft)); pt=np.zeros(len(Ft))
    for s in (0,1):
        yi=np.log(yI) if tr_=='log' else yI; yt=np.log(yT) if tr_=='log' else yT
        q=R.build(c,seed=s).fit(F,yi).predict(Ft); pi+=(np.exp(q) if tr_=='log' else q)/2
        q=R.build(c,seed=s).fit(F,yt).predict(Ft); pt+=(np.exp(q) if tr_=='log' else q)/2
    PI.append(oI); PT.append(oT); TI.append(pi); TT.append(pt); names.append('%s_%s'%(c['model'],c.get('featset','raw')))
    print('  [%d/%d] %-22s OOF iron %.5f time %.5f (%.0fs)'%(len(PI),len(picks),names[-1],wm(yI,oI),wm(yT,oT),time.time()-t0),flush=True)
PI=np.array(PI); PT=np.array(PT); TI=np.array(TI); TT=np.array(TT)
np.savez(W+r'\dreamrsi_new.npz',PI=PI,PT=PT,TI=TI,TT=TT,names=np.array(names))
# ---- 3) 合并原有24模型 ----
z=np.load(W+r'\v2_routeA_src.npz',allow_pickle=True)
PI_all=np.vstack([z['PI'],PI]); PT_all=np.vstack([z['PT'],PT]); TI_all=np.vstack([z['TI'],TI]); TT_all=np.vstack([z['TT'],TT])
names_all=list(z['models'])+names
print(); print('合并后模型总数:',len(names_all))
# ---- 4) L1堆叠 ----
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
sI=cv_l1(PI_all,yI); sT=cv_l1(PT_all,yT)
print('L1堆叠(%d模型) OOF: iron %.5f time %.5f -> %.3f 分  (原24模型: 96.013)'%(len(names_all),wm(yI,sI),wm(yT,sT),100-50*(wm(yI,sI)+wm(yT,sT))))
wI,bI=fit_l1(PI_all,yI); wT,bT=fit_l1(PT_all,yT)
top=np.argsort(-wI)[:6]; print('iron权重Top6:',', '.join('%s=%.3f'%(names_all[k],wI[k]) for k in top))
top=np.argsort(-wT)[:6]; print('time权重Top6:',', '.join('%s=%.3f'%(names_all[k],wT[k]) for k in top))
pI=np.maximum(TI_all.T@wI+bI,1.0); pT=np.maximum(TT_all.T@wT+bT,1.0)
out=pd.DataFrame({'sample_id':tpl.sample_id.values,'pred_tap_iron':np.round(pI,6),'pred_tap_time_len':np.round(pT,6)})
csv=TE+r'\result.csv'; out.to_csv(csv,index=False,encoding='utf-8')
zp=r'D:\AI+钢铁\bf_tap_predict_round2.zip'
if os.path.exists(zp): os.remove(zp)
zz=zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED); zz.write(csv,'result.csv'); zz.close()
print(); print('已更新提交包:',zp,os.path.getsize(zp),'bytes | 编号一致:',list(out.sample_id)==list(tpl.sample_id))
print('sha256:',hashlib.sha256(open(zp,'rb').read()).hexdigest()[:32])
print(out.describe().T.round(2).to_string())
