import numpy as np, pandas as pd
R=r'D:\AI+钢铁\初赛数据集'
tr=pd.read_csv(R+r'\train\train_samples.csv',parse_dates=['reference_time']).sort_values('reference_time').reset_index(drop=True)
bc=pd.read_csv(R+r'\train\burden_change.csv',parse_dates=['cal_time']).sort_values('cal_time').reset_index(drop=True)
ref=tr.reference_time.values
pos=np.searchsorted(ref,bc.cal_time.values)
prev_idx=np.clip(pos-1,0,len(ref)-1); next_idx=np.clip(pos,0,len(ref)-1)
d_prev=(bc.cal_time.values-ref[prev_idx])/np.timedelta64(1,'m')
d_next=(ref[next_idx]-bc.cal_time.values)/np.timedelta64(1,'m')
idx=np.where(d_next<d_prev,next_idx,prev_idx)
ok=(bc.cal_time.values<=ref[-1])
m=pd.DataFrame({'pig':bc.pig,'fuel':bc.fuel_rate,'iron':tr.tap_iron.values[idx],'time':tr.tap_time_len.values[idx],'ok':ok,'dmin':np.minimum(d_prev,d_next)})
print('事件数:',len(bc),' 落在训练期:',ok.sum())
print(m[m.ok][['pig','fuel','iron','time','dmin']].corr(numeric_only=True).round(3).to_string())
mm=m[m.ok].copy(); mm['bin']=pd.cut(mm.dmin,[0,20,60,120,300,1e9])
print()
print('按最近距离分组 (pig vs iron 相关 / 样本数):')
for k,g in mm.groupby('bin',observed=True):
    print(' ',k,len(g), round(g[['pig','iron']].corr().iloc[0,1],3) if len(g)>5 else 'NA')
print()
print('同时看 fuel_rate/coke_rate(g) vs iron:')
for c in ['fuel','pig']:
    print(' ',c, round(mm[[c,'iron']].corr().iloc[0,1],3))
