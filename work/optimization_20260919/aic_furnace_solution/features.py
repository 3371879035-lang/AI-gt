"""Deterministic causal feature construction. No fitting on validation/test data."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
import warnings
import numpy as np
from core import read_rows, numeric, seconds, asof_indices, permitted_history, opening_features

OP_WINDOWS=[3,6,12,24,72,168]

def _mean(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmean(x,axis=axis)

def process_features(query,times,values,columns,delay_hours=1):
    """An hourly row is conservatively available at clock+1h, not hour start."""
    order=np.argsort(times,kind='stable'); times=np.asarray(times)[order]+delay_hours*3600
    values=np.asarray(values)[order]; d=len(columns); idx=asof_indices(times,query)
    names=[f'op_{c}_last' for c in columns]+['op_age_hours']
    for lag in [3,12,24]: names += [f'op_{c}_lag{lag}h' for c in columns]
    for h in OP_WINDOWS:
        for stat in ['mean','std']+(['min','max'] if h in [6,24] else []):
            names += [f'op_{c}_{stat}{h}h' for c in columns]
    rows=[]
    for q,i in zip(query,idx):
        a=list(values[i]) if i>=0 else [np.nan]*d
        a += [(q-times[i])/3600 if i>=0 else np.nan]
        for lag in [3,12,24]:
            j=np.searchsorted(times,q-lag*3600,side='right')-1
            a+=list(values[j]) if j>=0 else [np.nan]*d
        for h in OP_WINDOWS:
            left=np.searchsorted(times,q-h*3600,side='right'); z=values[left:i+1]
            nstats=4 if h in [6,24] else 2
            if not len(z): a += [np.nan]*(nstats*d); continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                a+=list(np.nanmean(z,axis=0)); a+=list(np.nanstd(z,axis=0))
                if h in [6,24]: a+=list(np.nanmin(z,axis=0)); a+=list(np.nanmax(z,axis=0))
        rows.append(a)
    return np.asarray(rows), names

def burden_features(query, times, values, columns):
    order=np.argsort(times,kind='stable'); times=times[order]; values=values[order]
    names=[f'burden_{c}_last' for c in columns]+['burden_age_hours']
    names += [f'burden_{c}_delta' for c in columns]
    for h in [6,24,72,168]: names += [f'burden_{c}_mean{h}h' for c in columns]+[f'burden_count{h}h']
    out=[]
    for q in query:
        i=np.searchsorted(times,q,side='right')-1
        z=list(values[i]) if i>=0 else [np.nan]*len(columns)
        z += [(q-times[i])/3600 if i>=0 else np.nan]
        z += list(values[i]-values[i-1]) if i>=1 else [np.nan]*len(columns)
        for h in [6,24,72,168]:
            left=np.searchsorted(times,q-h*3600,side='right'); a=values[left:i+1]
            z += list(_mean(a,axis=0)) if len(a) else (list(values[i]) if i>=0 else [np.nan]*len(columns))
            z += [float(len(a))]
        out.append(z)
    return np.asarray(out),names

def monthly_history_features(query,spouts,history):
    """Freeze outcome history at MONTH START. Never sees target-month labels.

    This deliberately sacrifices some available online history in training to
    match an entire hidden month with no new outcomes supplied by the organizer.
    """
    ht=seconds([r['reference_time'] for r in history]); he=seconds([r['tap_end_time'] for r in history])
    hs=numeric(history,['spout_no']).ravel(); hy=numeric(history,['tap_iron','tap_time_len'])
    names=[]
    for scope in ['all','same']:
        for days in [7,28,56]:
            names += [f'hist_{scope}_{days}d_{t}_{stat}' for stat in ['median','std'] for t in ['iron','time']]
            names += [f'hist_{scope}_{days}d_rate_median',f'hist_{scope}_{days}d_count']
    out=[]; cache={}
    for q,s in zip(query,spouts):
        dt=datetime.fromisoformat(str(np.datetime64(int(q),'s')))
        cutoff=seconds([f'{dt.year:04d}-{dt.month:02d}-01 00:00:00'])[0]
        key=(cutoff,s)
        if key not in cache:
            valid=permitted_history(ht,he,cutoff); row=[]
            for scope in ['all','same']:
                for days in [7,28,56]:
                    keep=valid & (ht>=cutoff-days*86400)
                    if scope=='same': keep &= hs==s
                    z=hy[keep]
                    if len(z): row += list(np.median(z,axis=0))+list(np.std(z,axis=0))+[float(np.median(z[:,0]/z[:,1])),float(len(z))]
                    else: row += [np.nan]*5+[0.]
            cache[key]=row
        out.append(cache[key])
    return np.asarray(out),names

def build_features(data_dir: str | Path, test_name='test_a_samples.csv'):
    root=Path(data_dir); train=read_rows(root/'train/train_samples.csv'); test=read_rows(root/'test'/test_name)
    allrows=train+test
    query=seconds([r['reference_time'] for r in allrows]); spouts=numeric(allrows,['spout_no']).ravel()
    ids=[r['sample_id'] for r in allrows]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate sample IDs')
    opening_times=query.copy(); opening_spouts=spouts.copy(); taps=numeric(allrows,['tap_no']).ravel()
    # IDs and sequential tap numbers are NOT used as model features.
    cal=[]
    for r in allrows:
        dt=datetime.fromisoformat(r['reference_time']); h=dt.hour+dt.minute/60
        cal.append([int(r['spout_no']),np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),
                    np.sin(2*np.pi*dt.weekday()/7),np.cos(2*np.pi*dt.weekday()/7),
                    np.sin(2*np.pi*dt.timetuple().tm_yday/365.25),np.cos(2*np.pi*dt.timetuple().tm_yday/365.25)])
    pieces=[np.asarray(cal)]; names=['spout_no','hour_sin','hour_cos','weekday_sin','weekday_cos','year_sin','year_cos']
    a,n=opening_features(query,spouts,opening_times,opening_spouts,taps); pieces.append(a); names+=n
    op=read_rows(root/'train/operation_hourly.csv'); cols=[c for c in op[0] if c!='clock']; ox=numeric(op,cols)
    def col(c): return ox[:,cols.index(c)]
    # Ratios use explicit guards. Shutdown values remain zero with a separate flag.
    extra=np.column_stack([col('oxygen')/np.maximum(col('air_volume')*60,1),
                           col('coal_rate')/np.maximum(col('air_volume'),1),
                           col('cold_air_press')-col('hot_air_press'),
                           (col('air_volume')<1000).astype(float)])
    ox=np.column_stack([ox,extra]); cols+=['oxygen_air_ratio','coal_air_ratio','blast_pressure_loss','low_blast_flag']
    a,n=process_features(query,seconds([r['clock'] for r in op]),ox,cols,delay_hours=1); pieces.append(a); names+=n
    burden=read_rows(root/'train/burden_change.csv'); bc=[c for c in burden[0] if c!='cal_time']
    a,n=burden_features(query,seconds([r['cal_time'] for r in burden]),numeric(burden,bc),bc); pieces.append(a); names+=n
    history=read_rows(root/'train/tap_history_train.csv')
    a,n=monthly_history_features(query,spouts,history); pieces.append(a); names+=n
    X=np.column_stack(pieces).astype(np.float32); X[~np.isfinite(X)]=np.nan
    y=numeric(train,['tap_iron','tap_time_len'])
    hist_by_id={r['sample_id']:r for r in history}
    end=seconds([hist_by_id[r['sample_id']]['tap_end_time'] for r in train])
    # Demand history labels agree; current outcomes otherwise only serve as labels.
    for i,r in enumerate(train):
        h=hist_by_id[r['sample_id']]
        if any(abs(float(r[t])-float(h[t]))>1e-6 for t in ['tap_iron','tap_time_len']):
            raise ValueError('Training/history labels disagree')
    metadata={'ids':ids,'reference_time':[r['reference_time'] for r in allrows], 'train_count':len(train),
              'test_count':len(test),'feature_count':len(names),'feature_names':names,
              'hourly_availability_delay_hours':1,'history_policy':'outcomes strictly frozen at calendar month start'}
    return X,y,query,end,metadata
