"""Bounded synthetic thirteen-teacher fixture; no actual artifact loads."""
from pathlib import Path
import tempfile,json,hashlib
import frozen_teacher as s
CODE=b'''import numpy as np
import torch
from torch import nn
class Tiny(nn.Module):
 def __init__(self,d):
  super().__init__();self.weight=nn.Parameter(torch.arange(1,d+1,dtype=torch.float64)*.02)
 def forward(self,x):return torch.exp(4.5+x@self.weight)[:,None]
def validate_recipe(p):return p
def _model(d,scale,cols,p,seed):return Tiny(d)
'''
def entries(directory,fit,names):
    result=[]
    for i in range(13):
        folder=directory/str(i);folder.mkdir(parents=True)
        source=folder/'source.py';source.write_bytes(CODE)
        scope={};exec(CODE,scope);net=scope['_model'](len(names),None,None,None,None)
        checkpoint=dict(recipe=dict(input_features=names),seed=i,cols=[1],state_dict=net.state_dict(),center=[0.]*len(names),scale=[1.]*len(names))
        weights=folder/'weights.pt';s.torch.save(checkpoint,weights)
        metadata=folder/'MODEL.json';metadata.write_text(json.dumps(dict(fit_idx=fit,evaluation_labels_used=False)),encoding='utf-8')
        result.append(dict(checkpoint_path=str(weights),checkpoint_sha256=s.sha(weights),metadata_path=str(metadata),metadata_sha256=s.sha(metadata),source_path=str(source),source_sha256=s.sha(source),coefficient=.4276785714285714/13))
    return result
