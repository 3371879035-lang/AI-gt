"""Within-fit whole-field denoising before labeled relation context learning.

Only official fit inputs train the representation. Encoded ramps from a field
are always masked together. Pretraining uses a fixed budget, never query data,
query labels, deployment weights or the official evaluation service.
"""
import hashlib
import numpy as np
import torch
from torch import nn
from context_attention import ContextNet,RetrievalContextModel
from denoising_training import fit_network


class MaskedContextNet(ContextNet):
    def __init__(self,din,config):
        super().__init__(din,config)
        self.group_width=int(config['n_bins'])+1
        self.cat_width=din-21*self.group_width
        if self.cat_width<1:raise ValueError('Nominal field encoding absent')
        w=int(config['width'])
        self.mask_token=nn.Parameter(torch.zeros(din))
        self.mask_indicator=nn.Linear(22,w,bias=False)
        self.reconstruct=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,din))
        self.pretraining_curves=[]
        self.encode.requires_grad_(not bool(config.get('freeze_encoder',False)))
        self.set_auxiliary_grad(False)

    def set_auxiliary_grad(self,enabled):
        self.mask_token.requires_grad_(enabled)
        self.mask_indicator.requires_grad_(enabled)
        self.reconstruct.requires_grad_(enabled)

    def corrupt_fields(self,x,fields):
        if fields.shape!=(len(x),22) or fields.dtype!=torch.bool:
            raise ValueError('Expected whole-field boolean mask Nx22')
        channels=torch.cat((fields[:,:21].repeat_interleave(self.group_width,dim=1),fields[:,21:22].expand(-1,self.cat_width)),dim=1)
        return torch.where(channels,self.mask_token[None,:],x)

    def reconstruction_loss(self,x,fields):
        z=self.encode(self.corrupt_fields(x,fields))+self.mask_indicator(fields.float())
        out=self.reconstruct(z);boundary=21*self.group_width
        numeric=(out[:,:boundary]-x[:,:boundary]).square().reshape(len(x),21,self.group_width).mean(2)
        categorical=-(torch.log_softmax(out[:,boundary:],dim=1)*x[:,boundary:]).sum(1,keepdim=True)
        losses=torch.cat((numeric,categorical),dim=1)
        return (losses*fields).sum()/fields.sum().clamp_min(1)

    def pretrain_fit(self,tx,config,seed,callback=None):
        budget=int(config['pretrain_epochs']) if config.get('pretrain',True) else 0
        if not 0<=budget<=200:raise ValueError('Pretraining budget outside bounds')
        self.pretraining_curves=[]
        if budget:
            self.encode.requires_grad_(True);self.set_auxiliary_grad(True)
            parameters=list(self.encode.parameters())+[self.mask_token]+list(self.mask_indicator.parameters())+list(self.reconstruct.parameters())
            optimizer=torch.optim.AdamW(parameters,lr=.001,weight_decay=.001)
            rng=np.random.default_rng(int(seed)+730)
            def fields(n):
                mask=rng.random((n,22))<.35
                empty=np.flatnonzero(~mask.any(1))
                if len(empty):mask[empty,rng.integers(0,22,len(empty))]=True
                return torch.from_numpy(mask)
            evaluation_mask=fields(len(tx))
            def evaluate(epoch):
                self.eval()
                with torch.no_grad():value=float(self.reconstruction_loss(tx,evaluation_mask))
                self.pretraining_curves.append(dict(epoch=epoch,fit_masked_reconstruction_loss=value,fit_rows=len(tx),query_used=False))
            evaluate(0)
            for epoch in range(1,budget+1):
                if callback:callback()
                self.train();order=rng.permutation(len(tx))
                for start in range(0,len(tx),128):
                    ids=order[start:start+128];optimizer.zero_grad(set_to_none=True)
                    loss=self.reconstruction_loss(tx[ids],fields(len(ids)))
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite reconstruction loss')
                    loss.backward();nn.utils.clip_grad_norm_(parameters,5.);optimizer.step()
                if epoch%10==0 or epoch==budget:evaluate(epoch)
        self.set_auxiliary_grad(False)
        self.encode.requires_grad_(not bool(config.get('freeze_encoder',False)))
        self.encoder_pretrain_sha256=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in self.encode.parameters())).hexdigest()


class RetrievalMaskedContextModel(RetrievalContextModel):
    network_class=MaskedContextNet


DEFAULTS=dict(width=48,n_bins=4,neighbors=32,temperature=.12,memory_fraction=.75,
              target_mode='parent_residual',pair_values=True,joint_pc=False,pc_steps=3,pc_lr=.25,
              intermediate_weight=.25,energy_weight=.005,lr=.001,weight_decay=.001,batch_size=128,max_epochs=180,patience=25,
              pretrain=True,pretrain_epochs=100,freeze_encoder=True)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    return fit_network(RetrievalMaskedContextModel,DEFAULTS,config,x,y,parent,query_x,query_parent,names,seed,**kwargs)
