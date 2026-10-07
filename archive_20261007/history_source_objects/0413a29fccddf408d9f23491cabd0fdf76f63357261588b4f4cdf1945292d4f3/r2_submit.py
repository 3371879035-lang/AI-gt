import pandas as pd, numpy as np
R=r'D:\AI+钢铁\复赛数据'
tr=pd.read_csv(R+r'\复赛_train\train_samples.csv')
te=pd.read_csv(R+r'\复赛_test\test_samples.csv')
def wmape(y,c): return np.abs(y-c).sum()/np.abs(y).sum()
yi=tr.tap_iron.values; yt=tr.tap_time_len.values
print('训练集标签: iron 均值 %.4f 中位数 %.4f'%(yi.mean(),np.median(yi)))
print('            time 均值 %.4f 中位数 %.4f'%(yt.mean(),np.median(yt)))
print()
print('候选常数的训练集内 WMAPE(即期望表现):')
for nm,c in [('mean',yi.mean()),('median',np.median(yi))]:
    print('  iron %-7s c=%.3f -> WMAPE %.4f'%(nm,c,wmape(yi,c)))
for nm,c in [('mean',yt.mean()),('median',np.median(yt))]:
    print('  time %-7s c=%.3f -> WMAPE %.4f'%(nm,c,wmape(yt,c)))
ci=np.median(yi); ct=np.median(yt)
wi=wmape(yi,ci); wt=wmape(yt,ct)
print()
print('=> 中位数常数预测 训练集内 Score = 100*(1-0.5*%.4f-0.5*%.4f) = %.2f  (复赛基准线 80)'%(wi,wt,100*(1-.5*wi-.5*wt)))
# 生成提交文件
out=pd.DataFrame({'sample_id':te.sample_id.values,
                  'pred_tap_iron':np.round(ci,6),
                  'pred_tap_time_len':np.round(ct,6)})
p=R+r'\复赛_test\result.csv'
out.to_csv(p,index=False,encoding='utf-8')
print()
print('已写出: %s  形状 %s'%(p,out.shape))
print(out.head(5).to_string(index=False))
print('...')
print('sample_id 与 test_samples 完全一致:', list(out.sample_id)==list(te.sample_id))
print('无缺失/重复:', out.notna().all().all(), out.sample_id.is_unique)
