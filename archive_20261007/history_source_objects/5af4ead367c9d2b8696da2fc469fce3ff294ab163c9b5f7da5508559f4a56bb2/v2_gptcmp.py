# -*- coding: utf-8 -*-
"""分析 GPT 版预测与我们的差异来源"""
import numpy as np, pandas as pd, warnings, zipfile
warnings.filterwarnings('ignore')
TR=r'D:\AI+钢铁\复赛_train'; TE=r'D:\AI+钢铁\复赛_test'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
e=pd.read_csv(TE+r'\test_samples(1).csv').merge(pd.read_csv(TE+r'\test_features(1).csv'),on='sample_id')
o=pd.read_csv(TE+r'\result.csv')
g=pd.read_csv(zipfile.ZipFile(r'D:\AI+钢铁\work\gpt_ensemble.zip').open('result.csv'))
m=o.merge(g,on='sample_id',suffixes=('_o','_g')).merge(e,on='sample_id')
C=[c for c in e.columns if c not in ('sample_id','spout_no')]
print('=== 差异 Δ = GPT - 我们, 与特征的相关性 (iron) ===')
dI=m.pred_tap_iron_g-m.pred_tap_iron_o
co=pd.Series({c:np.corrcoef(m[c],dI)[0,1] for c in C+['spout_no']}).sort_values(key=abs,ascending=False)
print(co.head(8).round(4).to_string())
print()
print('=== 差异 Δ (time) 与特征的相关 ===')
dT=m.pred_tap_time_len_g-m.pred_tap_time_len_o
co2=pd.Series({c:np.corrcoef(m[c],dT)[0,1] for c in C+['spout_no']}).sort_values(key=abs,ascending=False)
print(co2.head(8).round(4).to_string())
print()
print('=== 我们的预测 vs GPT 预测, 与特征的关系(用线性回归看系数) ===')
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
X=StandardScaler().fit_transform(m[C].values)
for nm,y in [('our_iron',m.pred_tap_iron_o),('gpt_iron',m.pred_tap_iron_g),('our_time',m.pred_tap_time_len_o),('gpt_time',m.pred_tap_time_len_g)]:
    lr=LinearRegression().fit(X,y); r2=lr.score(X,y)
    top=pd.Series(lr.coef_[0] if lr.coef_.ndim>1 else lr.coef_,index=C).sort_values(key=abs,ascending=False).head(5)
    print('  %-9s 测试集上线性R2=%.4f  主系数: %s'%(nm,r2,', '.join('%s=%+.1f'%(k,v) for k,v in top.items())))
print()
print('=== 差异的分布特征 ===')
for nm,dd,y_o,y_g in [('iron',dI,o.pred_tap_iron,g.pred_tap_iron),('time',dT,o.pred_tap_time_len,g.pred_tap_time_len)]:
    big=np.argsort(-np.abs(dd.values))[:5]
    print('  %s 差异最大的5个样本:'%nm)
    for i in big:
        print('    %s  我们 %.2f | GPT %.2f  (差 %+.2f)'%(m.sample_id.iloc[i],y_o.iloc[i],y_g.iloc[i],dd.iloc[i]))
