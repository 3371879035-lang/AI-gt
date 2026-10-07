import pandas as pd, numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
pd.set_option('display.width',250)
R=r'D:\AI+钢铁\复赛数据'
tr=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf=pd.read_csv(R+r'\复赛_train\train_features.csv')
d=tr.merge(tf,on='sample_id').reset_index(drop=True)
cols=[c for c in tf.columns if c!='sample_id']
X=d[cols].values; yi=d.tap_iron.values; yt=d.tap_time_len.values
print('标签 std: iron %.3f time %.3f'%(yi.std(),yt.std()))
kf=KFold(5,shuffle=True,random_state=0)
for nm,y in [('tap_iron',yi),('tap_time_len',yt)]:
    m=lgb.LGBMRegressor(objective='l2',n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=20,verbose=-1)
    s=cross_val_score(m,X,y,cv=kf,scoring='r2')
    print('%s  LightGBM 5折CV R2 = %.4f (+-%.4f)  [mean基线 R2=0]'%(nm,s.mean(),s.std()))
# 逐特征分箱均值
print()
print('=== 各特征分10箱后的标签均值极差 / 标准误 ===')
out=[]
for c in cols:
    b=pd.qcut(d[c],10,duplicates='drop')
    g=d.groupby(b,observed=True).tap_iron.agg(['mean','std','size'])
    se=g['std']/np.sqrt(g['size'])
    spread=g['mean'].max()-g['mean'].min()
    out.append((c,spread, se.mean(), spread/ (se.mean()+1e-9)))
o=pd.DataFrame(out,columns=['feature','mean_spread','se','ratio']).sort_values('ratio',ascending=False)
print(o.round(3).to_string(index=False))
# sample_id hex 是否携带信息
h=d.sample_id.str.replace('R2S_TRAIN_','',regex=False).apply(lambda s:int(s,16))
print()
print('sample_id(hex->int) 与标签相关: iron %.3f time %.3f'%(np.corrcoef(h,yi)[0,1],np.corrcoef(h,yt)[0,1]))
print('行号 与标签相关: iron %.3f time %.3f'%(np.corrcoef(np.arange(len(d)),yi)[0,1],np.corrcoef(np.arange(len(d)),yt)[0,1]))
print('按 sample_id 排序后, 与标签相关: iron %.3f time %.3f'%(np.corrcoef(np.argsort(h.values),yi)[0,1],np.corrcoef(np.argsort(h.values),yt)[0,1]))
# 完全重复的特征行
dup=d.duplicated(cols).sum()
print('完全重复的特征行数:',dup)
# 连续样本的标签自相关(按文件顺序 / 按id顺序)
for order,nm in [(np.arange(len(d)),'文件顺序'),(np.argsort(h.values),'sample_id顺序')]:
    y2=yi[order]; y3=yt[order]
    print('%s: iron lag1自相关 %.3f  time lag1自相关 %.3f'%(nm,pd.Series(y2).autocorr(1),pd.Series(y3).autocorr(1)))
