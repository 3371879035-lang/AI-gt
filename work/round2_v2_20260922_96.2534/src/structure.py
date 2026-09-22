import numpy as np
import pandas as pd
from learnerclean import FEATURES
def relations(x):
    return pd.DataFrame({
        'r_press_sum':x.total_press_diff-x.upper_press_diff-x.lower_press_diff,
        'r_press_hot':x.hot_air_press-x.furnace_top_press-x.total_press_diff,
        'r_quality_prod':x.consumption*x.all_quality,
        'r_cold_hot_ratio':x.cold_air_press/x.hot_air_press,
        'r_fuel_gap':x.fuel_rate-x.coke_rate-x.coal_rate},index=x.index)


class StructureView:
    """Rebuild the prior B4 'struct' view; retained as an explicit control."""
    def fit(self,x):
        a=x[FEATURES];r=relations(x)
        self.mins=a.min();self.maxs=a.max();self.rc=r.median()
        self.rs=(r.quantile(.75)-r.quantile(.25)).replace(0,1)
        return self
    def transform(self,x):
        raw=x[FEATURES];a=raw.copy();edges=[]
        for c in FEATURES:
            lo=np.isclose(raw[c],self.mins[c],rtol=0,atol=max(1e-12,abs(self.mins[c])*1e-12)).astype(int)
            hi=np.isclose(raw[c],self.maxs[c],rtol=0,atol=max(1e-12,abs(self.maxs[c])*1e-12)).astype(int)
            a[c+'__at_min']=lo;a[c+'__at_max']=hi;edges.extend([lo,hi])
        a['edge_count']=np.sum(edges,axis=0)
        r=relations(x);zs=[]
        for c in r:
            z=(r[c]-self.rc[c])/(self.rs[c]+1e-12)
            a[c]=r[c];a[c+'__z']=z;a[c+'__absz']=np.abs(z);zs.append(np.abs(z))
        a['struct_noise_score']=np.mean(zs,axis=0)
        vals=np.vstack([raw.total_press_diff,raw.upper_press_diff+raw.lower_press_diff,raw.hot_air_press-raw.furnace_top_press])
        a['press_consensus']=np.median(vals,axis=0);a['press_spread']=np.ptp(vals,axis=0)
        a['quality_product_centered']=r['r_quality_prod']-self.rc['r_quality_prod']
        a['spout_no']=x.spout_no.astype(str)
        return a

