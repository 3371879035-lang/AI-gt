# Reproduce the V16 differential correction from frozen V15 result + official training/test data.
# This script intentionally keeps V15 as the anchor and learns only the pair-direction correction.
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

IC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TC=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IC+TC))

class IMQJoint:
    def __init__(self,pair,gamma=.5,centers=13,alpha=.3,pair_weight=.25):
        self.pair=pair;self.gamma=gamma;self.centers=centers;self.alpha=alpha;self.pair_weight=pair_weight
    def _phi(self,x,c):
        d=np.abs(x[:,None]-c[None,:]);return 1/np.sqrt(1+self.gamma*d*d)
    def fit(self,X,y):
        self.sc=StandardScaler().fit(X);z=self.sc.transform(X);self.cs=[];blocks=[]
        for j in range(z.shape[1]):
            c=np.quantile(z[:,j],np.linspace(.05,.95,self.centers));self.cs.append(c);blocks.append(self._phi(z[:,j],c))
        a,b=self.pair;A=blocks[a];B=blocks[b]
        blocks.append(self.pair_weight*(A[:,:,None]*B[:,None,:]).reshape(len(z),-1))
        self.model=Ridge(alpha=self.alpha).fit(np.concatenate(blocks,1),y);return self
    def predict(self,X):
        z=self.sc.transform(X);blocks=[self._phi(z[:,j],self.cs[j]) for j in range(z.shape[1])]
        a,b=self.pair;A=blocks[a];B=blocks[b]
        blocks.append(self.pair_weight*(A[:,:,None]*B[:,None,:]).reshape(len(z),-1))
        return self.model.predict(np.concatenate(blocks,1))

def make_candidate(train,test,v15,step):
    X=train[UC].to_numpy(float);Xt=test[UC].to_numpy(float)
    y=np.c_[np.log(train.tap_iron.to_numpy(float)),np.log(train.tap_time_len.to_numpy(float))]
    def raw(pair):
        q=IMQJoint((UC.index(pair[0]),UC.index(pair[1]))).fit(X,y).predict(Xt)
        return np.exp(q[:,0]-.35*q[:,1]+.35*np.log(v15.pred_tap_time_len.to_numpy(float)))
    fq=raw(('fuel_rate','all_quality'));tq=raw(('total_press_diff','all_quality'))
    iron=v15.pred_tap_iron.to_numpy(float)+step*(tq-fq)
    return pd.DataFrame({'sample_id':test.sample_id.astype(str),'pred_tap_iron':iron,'pred_tap_time_len':v15.pred_tap_time_len.to_numpy(float)})
