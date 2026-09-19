"""Different inductive biases for duration prediction; same chronological folds."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time,warnings
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge,HuberRegressor
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from run_experiments import prepare,HERE,metrics

warnings.filterwarnings('ignore',message='Skipping features without any observed values')
FACTORIES={
 'ridge_rate':lambda: Ridge(alpha=1000),
 'svr_rate':lambda: SVR(C=1,epsilon=.08,kernel='rbf'),
 'extra_rate':lambda:ExtraTreesRegressor(n_estimators=350,min_samples_leaf=20,max_features=.65,n_jobs=3,random_state=42),
 'hist_mae_rate':lambda:HistGradientBoostingRegressor(loss='absolute_error',max_iter=300,max_leaf_nodes=15,l2_regularization=10,learning_rate=.035,early_stopping=False,random_state=42),
}

def main():
    a,meta=prepare();out=HERE/'experiments';X=a['enhanced'];y=a['y'];t=a['t'][:len(y)];end=a['end']
    for name,factory in FACTORIES.items():
        for month in ['2024-09','2024-10','2024-11']:
            dest=out/f'{name}_{month}.npz'
            if dest.with_suffix('.json').exists():continue
            start=float(np.datetime64(month+'-01','s').astype(np.int64));finish=float((np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64))
            tr=(t<start)&(end<=start);va=(t>=start)&(t<finish);print('START',name,month,flush=True);tick=time.time()
            target=np.column_stack([y[:,0]/y[:,1],y[:,1]]);pred=[]
            for j in range(2):
                median=np.median(target[tr,j]);scale=np.std(target[tr,j])
                model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RobustScaler(),factory())
                model.fit(X[:len(y)][tr],(target[tr,j]-median)/scale)
                pred.append(model.predict(X[:len(y)][va])*scale+median)
            p=np.column_stack([pred[0]*pred[1],pred[1]]);p=np.maximum(p,1e-6)
            np.savez_compressed(dest,ids=np.array(meta['ids'][:len(y)])[va],pred=p,true=y[va],indices=np.flatnonzero(va))
            row={'case':name,'month':month,'n_train':int(tr.sum()),'n_valid':int(va.sum()),'feature_count':X.shape[1],'seconds':time.time()-tick,**metrics(y[va],p)}
            dest.with_suffix('.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
