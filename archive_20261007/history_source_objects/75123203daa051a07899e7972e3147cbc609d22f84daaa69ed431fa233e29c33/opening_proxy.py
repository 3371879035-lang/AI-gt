"""Duration PROXY, not labels: elapsed preceding opening interval minus fixed idle estimate.
The interval becomes observable at its second opening. No future opening is accessed.
"""
import numpy as np
import pandas as pd


def opening_proxy(samples):
    s=samples[['reference_time','spout_no']].copy().sort_values('reference_time',kind='stable')
    st=pd.DatetimeIndex(pd.to_datetime(s.reference_time));ports=s.spout_no.to_numpy()
    avail=st[1:];estimated=np.diff(st.as_unit('s').asi8)/60-12.
    estimated=np.where((estimated>=20)&(estimated<=360),estimated,np.nan)
    previous_port=ports[:-1];rows=[]
    for q,port in zip(pd.to_datetime(samples.reference_time),samples.spout_no):
        end=avail.searchsorted(q,side='right');row={}
        for scope in ['all','same']:
            for days in [1,3,7,14,28]:
                left=avail.searchsorted(q-pd.Timedelta(days=days),side='right')
                z=estimated[left:end]
                if scope=='same':z=z[previous_port[left:end]==port]
                z=z[np.isfinite(z)];prefix=f'proxy_{scope}_{days}d_'
                row[prefix+'count']=len(z)
                stats=[np.median(z),np.mean(z),np.std(z),np.quantile(z,.2),np.quantile(z,.8)] if len(z) else [np.nan]*5
                for name,val in zip(['median','mean','std','q20','q80'],stats):row[prefix+name]=val
        rows.append(row)
    return pd.DataFrame(rows).astype('float32')
