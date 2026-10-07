"""Test whether extrapolating recent level drift beats tree extrapolation."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time
import numpy as np
from sklearn.linear_model import QuantileRegressor
from run_experiments import HERE,prepare,metrics


def main():
    a,meta=prepare();names=meta['groups']['compact'];n=len(a['y']);y=a['y'];t=a['t'][:n];out=HERE/'experiments'
    wanted=['spout_no','hour_sin','hour_cos','op_air_volume_mean24h','op_oxygen_mean24h','op_hot_air_temp_mean24h','op_coal_rate_mean24h','op_gas_rate_mean24h','op_total_press_diff_mean24h','op_air_press_ratio_mean24h','burden_pig_last','burden_all_quality_last','burden_fuel_rate_last','burden_coke_rate_last']
    X=np.column_stack([a['t']/86400,a['compact'][:,[names.index(c) for c in wanted]]])[:n]
    for days in [90,180]:
        for month in ['2024-09','2024-10','2024-11']:
            tick=time.time();start=float(np.datetime64(month+'-01','s').astype(np.int64));finish=float((np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64))
            tr=(t<start)&(a['end']<=start)&(t>=start-days*86400);va=(t>=start)&(t<finish)
            median=np.nanmedian(X[tr],axis=0);spread=np.nanpercentile(X[tr],75,axis=0)-np.nanpercentile(X[tr],25,axis=0);spread=np.maximum(spread,1e-4)
            Z=np.clip(np.nan_to_num((X-median)/spread),-8,8)
            yy=np.column_stack([y[:,0]/y[:,1],y[:,1]]);pred=[]
            for j in range(2):
                center=np.median(yy[tr,j]);scale=np.std(yy[tr,j]);model=QuantileRegressor(quantile=.5,alpha=.025,solver='highs')
                model.fit(Z[tr],(yy[tr,j]-center)/scale);pred.append(model.predict(Z[va])*scale+center)
            rate=np.maximum(pred[0],.01);duration=np.maximum(pred[1],1.)
            original=np.load(out/f'original_rate_{month}.npz')['pred'];original_rate=original[:,0]/original[:,1]
            for name,r in [(f'trend{days}_rate',rate),(f'trend{days}_time_original_rate',original_rate)]:
                p=np.column_stack([r*duration,duration]);dest=out/f'{name}_{month}.npz'
                np.savez_compressed(dest,ids=np.array(meta['ids'][:n])[va],pred=p,true=y[va],indices=np.flatnonzero(va))
                row={'case':name,'month':month,'n_train':int(tr.sum()),'n_valid':int(va.sum()),'feature_count':X.shape[1],'seconds':time.time()-tick,**metrics(y[va],p)}
                dest.with_suffix('.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
