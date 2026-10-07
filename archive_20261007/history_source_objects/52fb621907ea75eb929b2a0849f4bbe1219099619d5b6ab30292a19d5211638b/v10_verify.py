# -*- coding: utf-8 -*-
"""重训V10 -> 预测测试集 + 在我自己的5折上验证增益"""
import sys, os, numpy as np, pandas as pd, time, warnings, hashlib, zipfile
warnings.filterwarnings('ignore')
sys.path.insert(0, r'D:\AI+钢铁\work\gpt_repo\work\parallel_rsi_v10_20260923\code')
from core import read_train, read_test, metrics, SEEDS, Anchor
from additive import AdditiveCandidate
from sklearn.model_selection import KFold
DATA=r'D:\AI+钢铁\work\gpt_repo\work\round2_v2_20260922_96.2534\data'
IRON35=dict(name='v10_i35',target=0,c=.35,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
IRON50=dict(name='v10_i50',target=0,c=.50,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
TIME=dict(name='v10_t',target=1,c=0.,gamma=1.,alpha=.03,pair_weight=.25,weight=.75)
def combine(base,traw,z35,z50):
    tp=.25*base[:,1]+.75*traw
    r35=np.exp(z35+.35*np.log(tp)); r50=np.exp(z50+.50*np.log(tp))
    return np.c_[.5*base[:,0]+.5*np.sqrt(r35*r50), tp]
def v10_pred(anchor,dtr,Dte):
    """训练两个latent核 + 时间核, 在Dte上预测"""
    b_tr=anchor.predict_all(dtr); b_te=anchor.predict_all(Dte)
    i35=AdditiveCandidate(IRON35,anchor).fit(dtr); i50=AdditiveCandidate(IRON50,anchor).fit(dtr)
    tm=AdditiveCandidate(TIME,anchor).fit(dtr)
    traw=tm.raw(Dte,{'V7A':b_te['V7A']})
    z35=i35.main.predict(Dte[i35.cols].to_numpy(float)); z50=i50.main.predict(Dte[i50.cols].to_numpy(float))
    return combine(b_te['V7A'],traw,z35,z50), b_te['V7A']
t0=time.time()
D=read_train(DATA); y=D[['tap_iron','tap_time_len']].to_numpy(float); n=len(D)
oV7A=np.zeros((n,2)); oV10=np.zeros((n,2)); oV8=np.zeros((n,2))
IRON8=dict(name='v8_i',target=0,c=.35,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
TIME8=dict(name='v8_t',target=1,c=0.,gamma=1.,alpha=.03,pair_weight=.25,weight=.5)
for k,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=0).split(D)):
    dtr=D.iloc[tr].reset_index(drop=True); dva=D.iloc[va].reset_index(drop=True)
    a=Anchor(seeds=SEEDS,historical=False).fit(dtr)
    p10,b=a,None
    p10,b=v10_pred(a,dtr,dva)
    oV7A[va]=b; oV10[va]=p10
    # V8 for comparison
    b_te=a.predict_all(dva)
    i8=AdditiveCandidate(IRON8,a).fit(dtr); t8=AdditiveCandidate(TIME8,a).fit(dtr)
    oV8[va]=np.column_stack([i8.predict(dva,base=b_te)[:,0], t8.predict(dva,base=b_te)[:,1]])
    print('  fold%d %.0fs  V7A %.4f | V8 %.4f | V10 %.4f'%(k,time.time()-t0,metrics(y[va],oV7A[va])['score'],metrics(y[va],oV8[va])['score'],metrics(y[va],oV10[va])['score']),flush=True)
m7=metrics(y,oV7A); m8=metrics(y,oV8); m10=metrics(y,oV10)
print()
print('【我的折上】V7A : iron %.5f time %.5f -> %.4f'%(m7['wmape_iron'],m7['wmape_time'],m7['score']))
print('【我的折上】V8  : iron %.5f time %.5f -> %.4f  (gain %+.4f)'%(m8['wmape_iron'],m8['wmape_time'],m8['score'],m8['score']-m7['score']))
print('【我的折上】V10 : iron %.5f time %.5f -> %.4f  (gain %+.4f)'%(m10['wmape_iron'],m10['wmape_time'],m10['score'],m10['score']-m7['score']))
np.savez(r'D:\AI+钢铁\work\v10_oof.npz',y=y,oV7A=oV7A,oV8=oV8,oV10=oV10)
# 全量重训 -> 测试预测
a_full=Anchor(seeds=SEEDS,historical=False).fit(D)
Dte=read_test(DATA)
pred,_=v10_pred(a_full,D,Dte)
out=pd.DataFrame({'sample_id':Dte.sample_id.astype(str),'pred_tap_iron':pred[:,0],'pred_tap_time_len':pred[:,1]})
csv=r'D:\AI+钢铁\work\result_v10_repro.csv'; out.to_csv(csv,index=False,float_format='%.10f')
zp=r'D:\AI+钢铁\submit_v10_joint.zip'
if os.path.exists(zp): os.remove(zp)
with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z: z.write(csv,'result.csv')
print(); print('已生成 %s (%d bytes)'%(zp,os.path.getsize(zp)))
print('result.csv sha256:',hashlib.sha256(open(csv,'rb').read()).hexdigest())
print('仓库声明 V10 result sha256: f46b1666bedae15fcfd38c61f26b799591b546d4bd5f2f9975347fd19a987e35')
print('（环境/库版本不同，哈希不必相同；关键是预测值是否一致）')
v10repo=pd.read_csv(r'D:\AI+钢铁\work\v10.csv') if os.path.exists(r'D:\AI+钢铁\work\v10.csv') else None
print('DONE',flush=True)
