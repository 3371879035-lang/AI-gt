"""Separated past time windows, with one-hour availability delay."""
import numpy as np
import pandas as pd

def lag_blocks(query,operation):
    op=operation.sort_values('clock',kind='stable').copy()
    available=pd.DatetimeIndex(pd.to_datetime(op.pop('clock')))+pd.Timedelta(hours=1)
    op.index=available
    # Derived quantities are hypotheses, not asserted physical equations.
    for name,num,den in [('oxygen_per_air','oxygen','air_volume'),
                         ('coal_per_air','coal_rate','air_volume'),
                         ('pressure_per_air','total_press_diff','air_volume'),
                         ('lower_pressure_share','lower_press_diff','total_press_diff')]:
        if num in op and den in op:
            op[name]=op[num]/op[den].where(op[den].abs()>1e-6)
    q=pd.DatetimeIndex(pd.to_datetime(query)); out={}
    # Actual timestamp membership, excluding both unavailable and too-old rows.
    for lo,hi in [(0,3),(3,6),(6,12),(12,24),(24,48),(48,96),(96,168)]:
        left=available.searchsorted(q-pd.Timedelta(hours=hi),side='right')
        right=available.searchsorted(q-pd.Timedelta(hours=lo),side='right')
        rows=op.to_numpy(dtype=float)
        means=[];stds=[]
        for l,r in zip(left,right):
            window=rows[l:r]
            if len(window):
                means.append(pd.DataFrame(window).mean().to_numpy())
                stds.append(pd.DataFrame(window).std(ddof=0).to_numpy())
            else:
                means.append(np.full(rows.shape[1],np.nan));stds.append(np.full(rows.shape[1],np.nan))
        for stat,values in [('mean',means),('std',stds)]:
            values=np.array(values)
            for j,name in enumerate(op.columns):out[f'block_{lo}_{hi}_{stat}_{name}']=values[:,j]
    return pd.DataFrame(out).replace([np.inf,-np.inf],np.nan).astype('float32')
