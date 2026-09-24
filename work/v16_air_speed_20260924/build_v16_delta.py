from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

UC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio','spout_no']

class IMQPairBasis:
    def __init__(self,cols,gamma=.5,centers=13,alpha=.3):
        self.cols=list(cols); self.gamma=gamma; self.centers=centers; self.alpha=alpha
    def _k(self,x,c):
        d=x[:,None]-c[None,:]
        return 1/np.sqrt(1+self.gamma*d*d)
    def fit(self,D,y):
        X=D[self.cols].to_numpy(float)
        self.sc=StandardScaler().fit(X); X=self.sc.transform(X)
        qs=np.linspace(.05,.95,self.centers); self.cs=[]; blocks=[]
        for j in range(X.shape[1]):
            c=np.quantile(X[:,j],qs); self.cs.append(c); blocks.append(self._k(X[:,j],c))
        a=self.cols.index('fuel_rate'); b=self.cols.index('all_quality')
        P=list(blocks); P.append((blocks[a][:,:,None]*blocks[b][:,None,:]).reshape(len(X),-1))
        self.model=Ridge(alpha=self.alpha).fit(np.concatenate(P,1),np.asarray(y,float))
        return self
    def predict(self,D):
        X=self.sc.transform(D[self.cols].to_numpy(float))
        blocks=[self._k(X[:,j],self.cs[j]) for j in range(X.shape[1])]
        a=self.cols.index('fuel_rate'); b=self.cols.index('all_quality')
        P=list(blocks); P.append((blocks[a][:,:,None]*blocks[b][:,None,:]).reshape(len(X),-1))
        return self.model.predict(np.concatenate(P,1))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',required=True)
    ap.add_argument('--v10-result',required=True)
    ap.add_argument('--v15-result',required=True)
    ap.add_argument('--output',default='result.csv')
    a=ap.parse_args(); d=Path(a.data_dir)
    tr=pd.read_csv(d/'train_samples.csv').merge(pd.read_csv(d/'train_features.csv'),on='sample_id')
    ts=pd.read_csv(d/'test_samples.csv'); te=ts.merge(pd.read_csv(d/'test_features.csv'),on='sample_id')
    v10=pd.read_csv(a.v10_result); v15=pd.read_csv(a.v15_result)
    assert ts.sample_id.astype(str).tolist()==v10.sample_id.astype(str).tolist()==v15.sample_id.astype(str).tolist()
    y=np.c_[np.log(tr.tap_iron.to_numpy(float)),np.log(tr.tap_time_len.to_numpy(float))]
    base=IMQPairBasis(UC).fit(tr,y)
    air=IMQPairBasis(UC+['air_speed']).fit(tr,y)
    qb=base.predict(te); qa=air.predict(te); t=v10.pred_tap_time_len.to_numpy(float)
    rb=np.exp(qb[:,0]-.35*qb[:,1]+.35*np.log(t)); ra=np.exp(qa[:,0]-.35*qa[:,1]+.35*np.log(t))
    iron=v15.pred_tap_iron.to_numpy(float)+.5*(ra-rb)
    out=pd.DataFrame({'sample_id':ts.sample_id.astype(str),'pred_tap_iron':iron,'pred_tap_time_len':v15.pred_tap_time_len.to_numpy(float)})
    assert len(out)==322 and out.sample_id.is_unique and np.isfinite(out.iloc[:,1:].to_numpy()).all()
    out.to_csv(a.output,index=False,float_format='%.10f')
if __name__=='__main__': main()
