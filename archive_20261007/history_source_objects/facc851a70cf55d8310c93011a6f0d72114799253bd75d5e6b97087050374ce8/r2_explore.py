import pandas as pd, numpy as np
pd.set_option('display.width',250)
R=r'D:\AI+钢铁\复赛数据'
tr=pd.read_csv(R+r'\复赛_train\train_samples.csv'); tf=pd.read_csv(R+r'\复赛_train\train_features.csv')
d=tr.merge(tf,on='sample_id')
cols=[c for c in tf.columns if c!='sample_id']
print('=== 与 tap_iron 的皮尔逊相关 ==='); print(d[cols+['tap_iron']].corr()['tap_iron'].drop('tap_iron').sort_values(ascending=False).round(3).to_string())
print(); print('=== 与 tap_time_len 的皮尔逊相关 ==='); print(d[cols+['tap_time_len']].corr()['tap_time_len'].drop('tap_time_len').sort_values(ascending=False).round(3).to_string())
print(); print('=== 与 spout_no ==='); print(d[['spout_no','tap_iron','tap_time_len']].corr().round(3).to_string())
print(); print('iron 与 time 相关: %.3f'%d[['tap_iron','tap_time_len']].corr().iloc[0,1])
# 特征之间的强相关(用于发现构造规则)
C=d[cols].corr().abs()
np.fill_diagonal(C.values,0)
idx=np.unravel_index(np.argsort(-C.values,axis=None)[:15],C.shape)
print(); print('=== 特征间最强相关对 ===')
for a,b in zip(*idx): print('  %-22s %-22s %.3f'%(cols[a],cols[b],C.values[a,b]))
