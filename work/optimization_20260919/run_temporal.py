"""Small CPU temporal CNN. Early stopping uses only a chronological training subset."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time,copy
import numpy as np,pandas as pd
import torch
from torch import nn
from run_experiments import prepare,HERE,DATA,metrics
from sequence_features import hourly_sequences
torch.set_num_threads(3)


class TemporalNet(nn.Module):
    def __init__(self,n_static):
        super().__init__()
        self.seq=nn.Sequential(nn.Conv1d(16,24,3,padding=2,dilation=2),nn.GELU(),nn.Conv1d(24,24,3,padding=4,dilation=4),nn.GELU())
        self.static=nn.Sequential(nn.Linear(n_static,24),nn.GELU())
        self.head=nn.Sequential(nn.Linear(24*3,24),nn.GELU(),nn.Dropout(.15),nn.Linear(24,2))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,seq,static,base):
        z=self.seq(seq.transpose(1,2));z=torch.cat([z.mean(2),z[:,:,-1],self.static(static)],dim=1)
        correction=self.head(z)*torch.tensor([.3,20.])
        rt=torch.clamp(base+correction,min=.01)
        return torch.stack([rt[:,0]*rt[:,1],rt[:,1]],dim=1)


def normalize(a,train,axes):
    center=np.nanmedian(a[train],axis=axes);center=np.nan_to_num(center)
    scale=np.nanstd(a[train],axis=axes);scale=np.where(scale>1e-6,scale,1.)
    return np.clip(np.nan_to_num((a-center)/scale),-6,6).astype('float32')


def main():
    a,meta=prepare();n=len(a['y']);y=a['y'];t=a['t'][:n];end=a['end'];out=HERE/'experiments'
    op=pd.read_csv(DATA/'train/operation_hourly.csv',parse_dates=['clock'])
    seq=hourly_sequences(pd.to_datetime(meta['reference_time']),op)
    static=a['compact'];names=meta['groups']['compact'];basecols=[names.index('hist_same_28d_rate_median'),names.index('hist_same_28d_time_median')]
    for month in ['2024-09','2024-10','2024-11']:
        dest=out/f'temporal_cnn_{month}.npz'
        if dest.with_suffix('.json').exists():continue
        tick=time.time();start=float(np.datetime64(month+'-01','s').astype(np.int64));finish=float((np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64))
        tr=(t<start)&(end<=start);va=(t>=start)&(t<finish);inner=start-28*86400
        it=np.flatnonzero(tr&(end<=inner));iv=np.flatnonzero(tr&(t>=inner))
        full=np.flatnonzero(tr);valid=np.flatnonzero(va)
        def tensors(train):
            ss=normalize(seq[:n],train,(0,1));xx=normalize(static[:n],train,0)
            bb=static[:n,basecols].copy();fallback=np.median(np.column_stack([y[train,0]/y[train,1],y[train,1]]),axis=0)
            bb=np.where(np.isfinite(bb),bb,fallback).astype('float32')
            return torch.from_numpy(ss),torch.from_numpy(xx),torch.from_numpy(bb)
        def fit(train,steps,val=None):
            torch.manual_seed(42);rng=np.random.default_rng(42);net=TemporalNet(static.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.03)
            ss,xx,bb=tensors(train);yy=torch.tensor(y,dtype=torch.float32);den=yy[train].mean(0);best=1e10;best_epoch=1;stale=0
            for epoch in range(steps):
                net.train();order=rng.permutation(train)
                for offset in range(0,len(order),128):
                    ids=order[offset:offset+128];opt.zero_grad();pred=net(ss[ids],xx[ids],bb[ids]);loss=(torch.abs(pred-yy[ids])/den).mean();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                if val is not None:
                    net.eval()
                    with torch.no_grad():loss=float((torch.abs(net(ss[val],xx[val],bb[val])-yy[val])/den).mean())
                    if loss<best-1e-5:best=loss;best_epoch=epoch+1;stale=0
                    else:stale+=1
                    if stale>=12:break
            net.eval()
            return net,(ss,xx,bb),best_epoch
        print('START temporal_cnn',month,flush=True)
        _,_,epochs=fit(it,100,iv);net,inputs,_=fit(full,epochs)
        with torch.no_grad():p=net(*[x[valid] for x in inputs]).numpy()
        np.savez_compressed(dest,ids=np.array(meta['ids'][:n])[va],pred=p,true=y[va],indices=valid)
        record={'case':'temporal_cnn','month':month,'n_train':int(tr.sum()),'n_valid':int(va.sum()),'feature_count':static.shape[1]+48*16,'selected_epochs_from_inner_training':epochs,'seconds':time.time()-tick,**metrics(y[va],p)}
        dest.with_suffix('.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
if __name__=='__main__':main()
