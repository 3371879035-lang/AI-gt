import numpy as np, pandas as pd
R=r'D:\AI+钢铁\初赛数据集'
tr=pd.read_csv(R+r'\train\train_samples.csv',parse_dates=['reference_time']).sort_values('reference_time').reset_index(drop=True)
print('tap_iron 分位数:'); print(tr.tap_iron.quantile([0,.001,.005,.01,.05,.25,.5,.75,.95,.99,.995,.999,1]).round(1).to_string())
print(); print('tap_time_len 分位数:'); print(tr.tap_time_len.quantile([0,.001,.005,.01,.05,.5,.95,.99,.999,1]).round(1).to_string())
print()
q=tr.tap_iron.quantile(0.9)
top=tr[tr.tap_iron>=q]
print('iron>=P90(%.0f) 的样本: %d 条, 占总量 %.1f%%, 占总绝对偏差(相对均值) %.1f%%'%(q,len(top),top.tap_iron.sum()/tr.tap_iron.sum()*100, np.abs(top.tap_iron-tr.tap_iron.mean()).sum()/np.abs(tr.tap_iron-tr.tap_iron.mean()).sum()*100))
print()
# 极端样本的时间分布
tr['ym']=tr.reference_time.dt.to_period('M')
print('各月 >800t 样本数:'); print(tr[tr.tap_iron>800].groupby('ym').size().to_string())
print('各月样本数:'); print(tr.groupby('ym').size().to_string())
print()
# 极端样本的间隔
tr['gap']=(tr.reference_time-tr.reference_time.shift(1)).dt.total_seconds()/60
print('>800t 样本的 gap 分布:'); print(tr.loc[tr.tap_iron>800,'gap'].describe().round(1).to_string())
print('全部样本 gap 分布:'); print(tr.gap.describe().round(1).to_string())
print()
# 长间隔(>300min)样本
long=tr[tr.gap>300]
print('gap>300min 样本 %d 条, iron 均值 %.1f (全样本 %.1f), time 均值 %.1f'%(len(long),long.tap_iron.mean(),tr.tap_iron.mean(),long.tap_time_len.mean()))
