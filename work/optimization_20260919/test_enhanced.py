import numpy as np
import pandas as pd
from enhanced_features import temporal_bank
from sequence_features import hourly_sequences
from opening_proxy import opening_proxy


def fixture():
    s=pd.DataFrame({'reference_time':pd.to_datetime(['2024-01-01 02:30','2024-01-01 04:00']), 'spout_no':[1,2]})
    o=pd.DataFrame({'clock':pd.to_datetime(['2024-01-01 00:00','2024-01-01 01:00','2024-01-01 02:00','2024-01-01 03:00','2024-01-01 04:00']), 'air_volume':[10.,20.,999.,30.,888.]})
    b=pd.DataFrame({'cal_time':pd.to_datetime(['2024-01-01 00:00','2024-01-01 02:30','2024-01-01 03:00']), 'pig':[100.,200.,999.]})
    return s,o,b


def test_hourly_interval_must_finish_before_prediction():
    x=temporal_bank(*fixture())
    assert x.loc[0,'dyn_air_volume_last']==20
    assert x.loc[1,'dyn_air_volume_last']==30
    assert x.loc[0,'event_pig_last']==200
    assert x.loc[0,'event_age_min']==0


def test_future_rows_and_labels_do_not_change_past():
    s,o,b=fixture(); x=temporal_bank(s,o,b)
    o.loc[o.clock>=pd.Timestamp('2024-01-01 02:00'),'air_volume']=-99999
    b.loc[b.cal_time>pd.Timestamp('2024-01-01 02:30'),'pig']=-99999
    s.loc[1,'reference_time']=pd.Timestamp('2024-01-02')
    s['tap_iron']=[123456,987654];s['tap_time_len']=[9999,9999]
    changed=temporal_bank(s,o,b)
    np.testing.assert_allclose(x.iloc[0],changed.iloc[0],equal_nan=True,rtol=0,atol=0)


def test_no_history_remains_missing_and_prev_opening_is_causal():
    s,o,b=fixture(); x=temporal_bank(s,o,b)
    assert np.isnan(x.loc[0,'cycle_prev_minutes'])
    assert x.loc[1,'cycle_prev_minutes']==90
    assert x.loc[0,'cycle_count6h']==0


def test_real_release_future_mutation_invariance():
    from pathlib import Path
    root=Path('D:/AI+钢铁/初赛数据集')
    samples=pd.concat([pd.read_csv(root/'train/train_samples.csv'),pd.read_csv(root/'test/test_a_samples.csv')],ignore_index=True)
    samples['reference_time']=pd.to_datetime(samples.reference_time)
    op=pd.read_csv(root/'train/operation_hourly.csv',parse_dates=['clock'])
    burden=pd.read_csv(root/'train/burden_change.csv',parse_dates=['cal_time'])
    cutoff=pd.Timestamp('2024-09-15 12:30')
    x=temporal_bank(samples,op,burden)
    op.loc[op.clock+pd.Timedelta(hours=1)>cutoff,op.columns!='clock']=123456.
    burden.loc[burden.cal_time>cutoff,burden.columns!='cal_time']=654321.
    changed=samples.copy();future=changed.reference_time>cutoff
    changed.loc[future,'reference_time']+=pd.Timedelta(days=100)
    changed['tap_iron']=-999.;changed['tap_time_len']=-999.
    z=temporal_bank(changed,op,burden)
    np.testing.assert_allclose(x.loc[~future],z.loc[~future],rtol=0,atol=0,equal_nan=True)


def test_sequence_ends_at_last_completed_hour_and_never_backfills():
    s,o,b=fixture()
    seq=hourly_sequences(s.reference_time,o,length=3)
    np.testing.assert_allclose(seq[0,:,0],[np.nan,10,20],equal_nan=True)
    o.loc[o.clock>=pd.Timestamp('2024-01-01 02:00'),'air_volume']=123456
    changed=hourly_sequences(s.reference_time,o,length=3)
    np.testing.assert_allclose(seq[0],changed[0],equal_nan=True)


def test_proxy_uses_previous_tap_port_and_current_opening_only():
    s=pd.DataFrame({'reference_time':pd.to_datetime(['2024-01-01 00:00','2024-01-01 02:00','2024-01-01 04:30']), 'spout_no':[1,2,1]})
    x=opening_proxy(s)
    assert np.isnan(x.loc[0,'proxy_all_7d_median'])
    assert x.loc[1,'proxy_all_7d_median']==108
    assert np.isnan(x.loc[1,'proxy_same_7d_median'])
    assert x.loc[2,'proxy_same_7d_median']==108
    s.loc[2,'reference_time']=pd.Timestamp('2024-02-01')
    z=opening_proxy(s)
    np.testing.assert_allclose(x.iloc[:2],z.iloc[:2],equal_nan=True)
