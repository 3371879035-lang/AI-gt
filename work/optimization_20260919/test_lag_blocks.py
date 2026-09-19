import numpy as np
import pandas as pd
from lag_blocks import lag_blocks

def test_interval_boundary_and_future_invariance():
    op=pd.DataFrame({'clock':pd.date_range('2024-01-01',periods=10,freq='h'),'x':np.arange(10,dtype=float)})
    q=pd.to_datetime(['2024-01-01 04:30'])
    result=lag_blocks(q,op)
    assert result.loc[0,'block_0_3_mean_x']==2
    assert result.loc[0,'block_3_6_mean_x']==0
    op.loc[op.clock>=pd.Timestamp('2024-01-01 04:00'),'x']=9999
    pd.testing.assert_frame_equal(result,lag_blocks(q,op))

def test_missing_past_and_no_future_backfill():
    op=pd.DataFrame({'clock':pd.to_datetime(['2024-01-01']), 'x':[10.]})
    result=lag_blocks(pd.to_datetime(['2024-01-01 00:30']),op)
    assert result.filter(like='mean').isna().all().all()

def test_real_data_future_mutation():
    op=pd.read_csv('D:/AI+钢铁/初赛数据集/train/operation_hourly.csv',parse_dates=['clock'])
    q=pd.to_datetime(['2024-09-15 12:30'])
    result=lag_blocks(q,op)
    op.loc[op.clock+pd.Timedelta(hours=1)>q[0],op.columns!='clock']=123456.
    pd.testing.assert_frame_equal(result,lag_blocks(q,op))
