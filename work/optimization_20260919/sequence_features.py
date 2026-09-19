import numpy as np
import pandas as pd


def hourly_sequences(query,operation,length=48):
    op=operation.sort_values('clock',kind='stable')
    available=pd.DatetimeIndex(pd.to_datetime(op.clock))+pd.Timedelta(hours=1)
    q=pd.DatetimeIndex(pd.to_datetime(query))
    values=op.drop(columns='clock').to_numpy(dtype='float32')
    out=[]
    for lag in range(length-1,-1,-1):
        ix=available.searchsorted(q-pd.Timedelta(hours=lag),side='right')-1
        x=values[np.maximum(ix,0)].copy();x[ix<0]=np.nan;out.append(x)
    return np.stack(out,axis=1)
