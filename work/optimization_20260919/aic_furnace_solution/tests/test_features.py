import numpy as np
from core import seconds
from features import process_features, monthly_history_features

def test_hourly_availability_and_future_invariance():
    q=np.array([3600.,7200.]); t=np.array([0.,3600.,7200.,10800.]); x=np.array([[1.],[2.],[900.],[999.]])
    a,n=process_features(q,t,x,['signal'],delay_hours=1)
    x[2:]=500000
    b,_=process_features(q,t,x,['signal'],delay_hours=1)
    np.testing.assert_allclose(a,b,equal_nan=True)
    assert a[0,n.index('op_signal_last')]==1
    assert a[1,n.index('op_signal_last')]==2

def test_monthly_history_does_not_see_month_labels():
    h=[dict(reference_time='2024-08-30 12:00:00',tap_end_time='2024-08-30 14:00:00',spout_no='1',tap_iron='500',tap_time_len='120'),
       dict(reference_time='2024-09-01 12:00:00',tap_end_time='2024-09-01 14:00:00',spout_no='1',tap_iron='600',tap_time_len='140'),
       dict(reference_time='2024-08-31 23:00:00',tap_end_time='2024-09-01 02:00:00',spout_no='1',tap_iron='10000',tap_time_len='180')]
    q=seconds(['2024-09-20 00:00:00'])
    a,n=monthly_history_features(q,np.array([1]),h)
    h[1]['tap_iron']='99999'; h[2]['tap_iron']='99999'
    b,_=monthly_history_features(q,np.array([1]),h)
    np.testing.assert_allclose(a,b,equal_nan=True)
    assert a[0,n.index('hist_same_28d_iron_median')]==500
