import numpy as np, pandas as pd
R=r'D:\AI+钢铁\初赛数据集'
op=pd.read_csv(R+r'\train\operation_hourly.csv',parse_dates=['clock'])
bc=pd.read_csv(R+r'\train\burden_change.csv',parse_dates=['cal_time'])
tc=pd.read_csv(R+r'\test\test_c_samples.csv',parse_dates=['reference_time'])
print('burden 重复时间戳行数:',bc.duplicated('cal_time').sum())
print('burden 负值列:', (bc.select_dtypes('number')<0).sum().to_dict())
print('op 负值列:', (op.select_dtypes('number')<0).sum().to_dict())
print()
print('test_c 中无过程数据(晚于 2025-03-25 23:00)的样本:')
print(tc[tc.reference_time>pd.Timestamp('2025-03-25 23:00')][['sample_id','tap_no','spout_no','reference_time']].to_string(index=False))
print()
# 样本表连续性
for nm,df in [('train',pd.read_csv(R+r'\train\train_samples.csv',parse_dates=['reference_time'])),
              ('test_a',pd.read_csv(R+r'\test\test_a_samples.csv',parse_dates=['reference_time'])),
              ('test_b',pd.read_csv(R+r'\test\test_b_samples.csv',parse_dates=['reference_time'])),
              ('test_c',tc)]:
    d=df.tap_no.diff()
    print('%s: sample_id 唯一 %s, tap_no 连续递增 %s (间隔: %s)'%(nm,df.sample_id.is_unique,(d.dropna()==1).all(),sorted(d.dropna().unique())))
print()
# 时间覆盖: 每个测试样本最近一条变料
bci=bc.groupby('cal_time').mean(numeric_only=True).sort_index()
for nm,df in [('test_a',pd.read_csv(R+r'\test\test_a_samples.csv',parse_dates=['reference_time'])),
              ('test_b',pd.read_csv(R+r'\test\test_b_samples.csv',parse_dates=['reference_time'])),
              ('test_c',tc)]:
    pos=bci.index.searchsorted(df.reference_time.values)
    age=(df.reference_time.values-bci.index[np.clip(pos-1,0,len(bci)-1)].values)/np.timedelta64(1,'m')
    print('%s: 距最近变料记录(分钟) 中位数 %.0f 最大 %.0f'%(nm,np.median(age),age.max()))
