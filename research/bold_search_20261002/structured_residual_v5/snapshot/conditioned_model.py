"""Change finite IMQ function coordinates, not the actual T2 data source."""
import math
import numpy as np
import torch
from residual_model import T2ResidualPrior,validate_input
class ConditionedIMQ(T2ResidualPrior):
    def _conditioning(self,x):
        x=validate_input(x)
        kind=self.cfg.get('conditioning','mean')
        raw=np.asarray(x[:,:22],float)
        if kind=='raw':return raw
        if kind=='mean':return np.column_stack((raw,np.log(x[:,-2:]/self.units)))
        if kind=='factor':
            logtime=np.log(x[:,-1]/self.units[1])
            lograte=np.log((x[:,-2]/x[:,-1])/(self.units[0]/self.units[1]))
            return np.column_stack((raw,lograte,logtime))
        raise ValueError('Unknown conditioning coordinates')
    def _raw_features(self,z):
        distances=z.unsqueeze(-1)-self.knots.unsqueeze(0)
        basis=(1.+.6*distances.square()).rsqrt()/math.sqrt(6.)
        columns=[basis.flatten(1),torch.ones((len(z),1),dtype=z.dtype)*.4]
        # Only the declared finite historical pair prior; no label-selected query pairs.
        for a,b in self.pairs:
            if max(a,b)<z.shape[1]:columns.append(basis[:,a]*basis[:,b])
        value=torch.cat(columns,1)
        output=torch.zeros((len(z),2,2*value.shape[1]),dtype=z.dtype)
        output[:,0,:value.shape[1]]=value;output[:,1,value.shape[1]:]=value
        return output
def create(cfg):return ConditionedIMQ(cfg)
