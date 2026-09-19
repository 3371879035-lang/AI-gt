"""Additional features from already observable process/event/opening records only."""
import numpy as np
import pandas as pd


def temporal_bank(samples, operation, burden):
    q=pd.DatetimeIndex(pd.to_datetime(samples.reference_time))
    cols={}
    def lookup(frame, clock, prefix, lag=0):
        # Values at timestamp are available. No backfill from the first future row.
        times=pd.DatetimeIndex(clock)
        ix=times.searchsorted(q-pd.Timedelta(hours=lag),side='right')-1
        a=frame.to_numpy(dtype=float)[np.maximum(ix,0)].copy(); a[ix<0]=np.nan
        for j,c in enumerate(frame.columns): cols[prefix+c]=a[:,j]
    op=operation.sort_values('clock',kind='stable').copy()
    clock=pd.to_datetime(op.pop('clock'))+pd.Timedelta(hours=1)
    op.index=pd.DatetimeIndex(clock)
    lookup(op.rename(columns=lambda c:c+'_last'),clock,'dyn_')
    for lag in [1,2,4,8,16,48]:
        lookup(op,clock,f'dyn_lag{lag}_',lag)
    for h in [4,12,48,120]:
        roll=op.rolling(f'{h}h',min_periods=1)
        lookup(roll.mean(),clock,f'dyn_mean{h}_')
        lookup(roll.std(),clock,f'dyn_std{h}_')
        lookup(op-roll.mean(),clock,f'dyn_dev{h}_')
    for span in [6,24,72]:
        lookup(op.ewm(span=span,adjust=False).mean(),clock,f'dyn_ewm{span}_')
    # Zero values retained; separate zero-rate and causal cleaned-state alternative.
    lookup(op.eq(0).astype(float).rolling('24h',min_periods=1).mean(),clock,'dyn_zero24_')
    lookup(op.mask(op.eq(0)).ffill().ewm(span=12,adjust=False).mean(),clock,'clean_ewm12_')
    for lag in [1,6,24]:
        for c in op.columns:
            # Timestamp lookup, not row offset: robust to irregular hourly data.
            ix=pd.DatetimeIndex(clock).searchsorted(q-pd.Timedelta(hours=lag),side='right')-1
            past=op[c].to_numpy()[np.maximum(ix,0)].copy(); past[ix<0]=np.nan
            cols[f'dyn_diff{lag}_{c}']=cols[f'dyn_{c}_last']-past
    b=burden.sort_values('cal_time',kind='stable').copy()
    bt=pd.DatetimeIndex(pd.to_datetime(b.pop('cal_time'))); b.index=bt
    lookup(b.rename(columns=lambda c:c+'_last'),bt,'event_')
    bi=bt.searchsorted(q,side='right')-1
    cols['event_age_min']=np.where(bi>=0,(q-bt[np.maximum(bi,0)]).total_seconds()/60,np.nan)
    intervals=np.r_[np.nan,np.diff(bt.as_unit('s').asi8)/60]
    cols['event_prev_gap']=np.where(bi>=0,intervals[np.maximum(bi,0)],np.nan)
    for lag in [2,6,12,24,48,96]: lookup(b,bt,f'event_lag{lag}_',lag)
    for h in [6,24,72]:
        roll=b.rolling(f'{h}h',min_periods=1)
        lookup(roll.mean(),bt,f'event_mean{h}_')
        lookup(roll.std(),bt,f'event_std{h}_')
        cols[f'event_count{h}h']=bt.searchsorted(q,side='right')-bt.searchsorted(q-pd.Timedelta(hours=h),side='right')
    s=samples[['reference_time','spout_no']].copy().sort_values('reference_time',kind='stable')
    st=pd.DatetimeIndex(pd.to_datetime(s.reference_time)); sp=s.spout_no.to_numpy()
    cycles=[]
    for at,port in zip(q,samples.spout_no):
        end=st.searchsorted(at,side='left'); prev=st[:end]; same=prev[sp[:end]==port]
        gaps=np.diff(prev.as_unit('s').asi8)/60
        row={'cycle_prev_minutes':(at-prev[-1]).total_seconds()/60 if end else np.nan,
             'cycle_same_minutes':(at-same[-1]).total_seconds()/60 if len(same) else np.nan,
             'cycle_same_run':0.,'cycle_spout_switch':float(sp[end-1]!=port) if end else np.nan}
        for z in sp[:end][::-1]:
            if z!=port: break
            row['cycle_same_run']+=1
        for h in [6,12,24,48,72,168]:
            row[f'cycle_count{h}h']=end-st.searchsorted(at-pd.Timedelta(hours=h),side='left')
            row[f'cycle_same_count{h}h']=int(((prev>=at-pd.Timedelta(hours=h))&(sp[:end]==port)).sum())
        for k in [3,6,12]:
            row[f'cycle_gaptrend{k}']=float(gaps[-1]-np.median(gaps[-k:])) if len(gaps) else np.nan
        cycles.append(row)
    for c in cycles[0]: cols[c]=[row[c] for row in cycles]
    cols['clock_hour']=q.hour+q.minute/60
    cols['clock_minute']=q.minute
    cols['clock_weekday']=q.dayofweek
    cols['clock_month']=q.month
    cols['clock_day_in_month']=q.day
    cols['port']=samples.spout_no.to_numpy(dtype=float)
    return pd.DataFrame(cols).replace([np.inf,-np.inf],np.nan).astype('float32')
