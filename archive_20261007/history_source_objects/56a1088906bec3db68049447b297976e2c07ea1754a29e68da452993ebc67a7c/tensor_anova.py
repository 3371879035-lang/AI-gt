"""Smooth neural field effects with factorized distinct-field interactions.

Architecture ideas only from neural additive and higher-order factorization
machines. Original fit-local CPU implementation; no imported weights/data.
Order is field interaction order, never time or sample sequence.
"""
import math
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,TabularModel,fit_network

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')

def distinct_interactions(factors,order):
    """Elementary symmetric polynomial per target/rank, without repeated fields."""
    if order==1:return factors.sum(-2)
    s1=factors.sum(-2);s2=factors.square().sum(-2)
    if order==2:return (s1.square()-s2)/2
    if order==3:return (s1.pow(3)-3*s1*s2+2*factors.pow(3).sum(-2))/6
    raise ValueError('Only explicitly tested interaction orders1..3')

class TensorANOVANet(nn.Module):
    def __init__(self,din,c):
        super().__init__();self.config=c
        self.numeric_width=int(c['n_bins'])+1;cat=din-21*self.numeric_width
        if cat<1:raise ValueError('Nominal category encoding missing')
        self.field_width=max(self.numeric_width,cat);self.cat_width=cat
        self.rank=int(c['rank']);self.order=int(c['interaction_order']);h=int(c['field_hidden'])
        if self.order not in (1,3):raise ValueError('Only frozen additive and pair+triple recipes')
        self.register_buffer('anchor',torch.tensor(c['fit_anchor'],dtype=torch.float32))
        self.register_buffer('mask',torch.tensor(c['target_field_mask'],dtype=torch.float32))
        if self.anchor.shape!=(din,) or self.mask.shape!=(2,22):raise ValueError('Fit schema dimensions differ')
        self.field_w=nn.Parameter(torch.randn(2,22,self.field_width,h)/math.sqrt(self.field_width))
        self.field_b=nn.Parameter(torch.zeros(2,22,h))
        self.main_w=nn.Parameter(torch.randn(2,22,h)*.08)
        self.bias=nn.Parameter(torch.zeros(2))
        # Separate order-specific CP factors; only nonlinear functions of one
        # field enter each factor, so no field is repeated in a tensor product.
        if self.order>1:
            self.factor_w=nn.Parameter(torch.randn(2,2,22,self.field_width,self.rank)*.25/math.sqrt(self.field_width))
            self.factor_b=nn.Parameter(torch.zeros(2,2,22,self.rank))
            self.factor_coeff=nn.Parameter(torch.randn(2,2,self.rank)*.15)
    def packets(self,x):
        numeric=x[:,:21*self.numeric_width].reshape(len(x),21,self.numeric_width)
        numeric=torch.nn.functional.pad(numeric,(0,self.field_width-self.numeric_width))
        category=torch.nn.functional.pad(x[:,21*self.numeric_width:],(0,self.field_width-self.cat_width))
        return torch.cat((numeric,category[:,None,:]),1)
    def components(self,x):
        q=self.packets(x);a=self.packets(self.anchor[None])[0]
        h=torch.nn.functional.gelu(torch.einsum('bfd,tfdh->btfh',q,self.field_w)+self.field_b)
        ha=torch.nn.functional.gelu(torch.einsum('fd,tfdh->tfh',a,self.field_w)+self.field_b)
        main=torch.einsum('btfh,tfh->btf',h-ha,self.main_w)*self.mask
        main=main.sum(-1)/self.mask.sum(-1).sqrt().clamp_min(1)
        interactions=[]
        if self.order>1:
            for j,k in enumerate((2,3)):
                f=torch.tanh(torch.einsum('bfd,tfdr->btfr',q,self.factor_w[j])+self.factor_b[j])
                fa=torch.tanh(torch.einsum('fd,tfdr->tfr',a,self.factor_w[j])+self.factor_b[j])
                f=(f-fa)*self.mask[None,:,:,None]
                value=distinct_interactions(f,k)
                # Normalize each target by its own number of distinct products.
                count=self.mask.sum(-1).long().tolist()
                norm=torch.tensor([math.sqrt(max(math.comb(n,k),1)) if n>=k else 1. for n in count],device=x.device)
                interactions.append((value*self.factor_coeff[j]).sum(-1)/math.sqrt(self.rank)/norm)
        return main,interactions
    def forward(self,x,steps=None,training_graph=False):
        main,terms=self.components(x)
        p=self.bias+main
        for term in terms:p=p+term
        return p[:,None,:],{}

class TensorANOVAModel(TabularModel):
    network_class=TensorANOVANet

DEFAULTS=dict(n_bins=8,field_hidden=16,rank=8,interaction_order=3,
 target_schema='time_recipe',target_mode='direct',lr=.003,weight_decay=.0003,
 batch_size=128,max_epochs=240,patience=35)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    c={**DEFAULTS,**config}
    if kwargs.get('selected_settings') is not None:
        # Refit its representation on the current fit rows. Never reuse inner
        # anchors, category population or full-training deployment statistics.
        for k in DEFAULTS:
            if k in kwargs['selected_settings']:c[k]=kwargs['selected_settings'][k]
    prep=Preprocessor(x,names,int(c['n_bins']))
    c['fit_anchor']=prep.transform(x).mean(0).tolist()
    fields=[names[i] for i in prep.num_indices]+['spout_no']
    mask=np.ones((2,22),float)
    if c['target_schema']=='time_recipe':mask[1]=[float(n in TIME_FIELDS) for n in fields]
    elif c['target_schema']!='all_fields':raise ValueError('Unknown target schema')
    c['target_field_mask']=mask.tolist()
    value=fit_network(TensorANOVAModel,DEFAULTS,c,x,y,parent,query_x,query_parent,names,seed,**kwargs)
    # These aggregate fit buffers are serialized with the model, not exposed
    # as selected knobs or reused for outer refit preprocessing.
    value['selected_settings'].pop('fit_anchor',None)
    value['selected_settings'].pop('target_field_mask',None)
    value['selected_settings'].update(distinct_fields_not_sample_order=True,fit_only_anchor=True,
       cp_factors_shared_across_field_combinations=True,direct_target_L1_not_energy_agreement=True)
    return value
