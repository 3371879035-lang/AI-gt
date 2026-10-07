"""Exact neural class bodies from cloud table_episode_learner; runtime-only GPU fork."""
import math
import torch
from torch import nn
class Attention(nn.Module):
 def __init__(self,d,h):
  super().__init__();self.h=h;self.dh=d//h;self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
 def split(self,x):
  q,k,v=self.qkv(x).chunk(3,dim=-1)
  return [a.reshape(*a.shape[:-1],self.h,self.dh).transpose(-3,-2) for a in (q,k,v)]
 def dense(self,x):
  q,k,v=self.split(x);w=(q@k.transpose(-1,-2))*self.dh**-.5
  return self.out((w.softmax(-1)@v).transpose(-3,-2).flatten(-2))
 def cache_context(self,c):
  cq,ck,cv=self.split(c);cout=((cq@ck.transpose(-1,-2))*self.dh**-.5).softmax(-1)@cv
  return self.out(cout.transpose(-3,-2).flatten(-2)),(ck,cv)
 def query_cached(self,q,kv):
  ck,cv=kv;qq,qk,qv=self.split(q);score_ctx=(qq@ck.transpose(-1,-2))*self.dh**-.5;score_self=(qq*qk).sum(-1,keepdim=True)*self.dh**-.5
  w=torch.cat([score_ctx,score_self],-1).softmax(-1);qout=w[...,:ck.shape[-2]]@cv+w[...,-1:]*qv
  return self.out(qout.transpose(-3,-2).flatten(-2))
 def context_query(self,c,q):
  cq,ck,cv=self.split(c);qq,qk,qv=self.split(q)
  cout=((cq@ck.transpose(-1,-2))*self.dh**-.5).softmax(-1)@cv
  score_ctx=(qq@ck.transpose(-1,-2))*self.dh**-.5
  score_self=(qq*qk).sum(-1,keepdim=True)*self.dh**-.5
  w=torch.cat([score_ctx,score_self],-1).softmax(-1)
  qout=w[...,:c.shape[-2]]@cv+w[...,-1:]*qv
  return self.out(cout.transpose(-3,-2).flatten(-2)),self.out(qout.transpose(-3,-2).flatten(-2))

class Block(nn.Module):
 def __init__(self,c):
  super().__init__();d=c['d'];self.fln=nn.LayerNorm(d);self.fattn=Attention(d,c['heads']);self.rln=nn.LayerNorm(d);self.rattn=Attention(d,c['heads']);self.mln=nn.LayerNorm(d);self.mlp=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
 def forward(self,ctx,query):
  ctx=ctx+self.fattn.dense(self.fln(ctx));query=query+self.fattn.dense(self.fln(query))
  # [B,R,G,D] -> row attention independently for every feature token.
  a,b=self.rattn.context_query(self.rln(ctx).transpose(1,2),self.rln(query).transpose(1,2))
  ctx=ctx+a.transpose(1,2);query=query+b.transpose(1,2)
  return ctx+self.mlp(self.mln(ctx)),query+self.mlp(self.mln(query))
 def prepare_context(self,ctx):
  ctx=ctx+self.fattn.dense(self.fln(ctx));a,kv=self.rattn.cache_context(self.rln(ctx).transpose(1,2));ctx=ctx+a.transpose(1,2)
  return ctx+self.mlp(self.mln(ctx)),kv
 def query_from_cache(self,query,kv):
  query=query+self.fattn.dense(self.fln(query));b=self.rattn.query_cached(self.rln(query).transpose(1,2),kv);query=query+b.transpose(1,2)
  return query+self.mlp(self.mln(query))

class EpisodeTransformer(nn.Module):
 def __init__(self,n_tasks,config=None):
  super().__init__();self.config=CONFIG.copy() if config is None else config.copy();c=self.config;d=c['d'];self.groups=math.ceil(c['numeric_inputs']/c['group']);self.tokens=self.groups+2
  self.encoder=nn.Sequential(nn.Linear(2*c['group'],d),nn.GELU(),nn.Linear(d,d))
  self.label_encoder=nn.Sequential(nn.Linear(2,d),nn.GELU(),nn.Linear(d,d));self.category=nn.Embedding(c['category_cardinality'],d)
  self.feature_identity=nn.Parameter(torch.randn(self.tokens,d)*.02);self.task_identity=nn.Embedding(n_tasks,d);self.row_role=nn.Embedding(2,d)
  self.thinking=nn.Parameter(torch.randn(c['thinking'],self.tokens,d)*.02)
  self.blocks=nn.ModuleList([Block(c) for _ in range(c['blocks'])]);self.readout=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
 def encode(self,x,cat,visible,y,known,task):
  # x: [B,R,21], visible: [B,21]. Caller cannot transmit query labels: y/known support-only.
  b,r,n=x.shape;g=self.config['group'];pad=self.groups*g-n
  xx=torch.where(visible[:,None,:],x,torch.zeros_like(x));vv=visible[:,None,:].expand(b,r,n).float()
  xx=torch.nn.functional.pad(xx,(0,pad));vv=torch.nn.functional.pad(vv,(0,pad));num=self.encoder(torch.cat([xx.reshape(b,r,self.groups,g),vv.reshape(b,r,self.groups,g)],-1))
  label=self.label_encoder(torch.stack([y,known],-1))[:,:,None,:];ct=self.category(cat)[:,:,None,:]
  h=torch.cat([num,ct,label],2)+self.feature_identity[None,None,:,:]+self.task_identity(task)[:,None,None,:]
  return h+self.row_role(known.long())[:,:,None,:]
 def forward(self,sx,sc,sy,qx,qc,visible,task):
  b,s,_=sx.shape;_,q,_=qx.shape
  ctx=self.encode(sx,sc,visible,sy,torch.ones_like(sy),task)
  query=self.encode(qx,qc,visible,torch.zeros((b,q),device=qx.device,dtype=qx.dtype),torch.zeros((b,q),device=qx.device,dtype=qx.dtype),task)
  think=self.thinking[None,:,:,:].expand(b,-1,-1,-1)+self.task_identity(task)[:,None,None,:]
  ctx=torch.cat([ctx,think],1)
  for block in self.blocks:ctx,query=block(ctx,query)
  return self.readout(query[:,:,-1,:]).squeeze(-1)
 def prepare_context(self,sx,sc,sy,visible,task):
  b,s,_=sx.shape;ctx=self.encode(sx,sc,visible,sy,torch.ones_like(sy),task)
  think=self.thinking[None,:,:,:].expand(b,-1,-1,-1)+self.task_identity(task)[:,None,None,:];ctx=torch.cat([ctx,think],1);layers=[]
  for block in self.blocks:ctx,kv=block.prepare_context(ctx);layers.append(kv)
  return dict(layers=layers,visible=visible,task=task)
 def query_from_context(self,qx,qc,cache):
  b,q,_=qx.shape;zero=torch.zeros((b,q),device=qx.device,dtype=qx.dtype);query=self.encode(qx,qc,cache['visible'],zero,zero,cache['task'])
  for block,kv in zip(self.blocks,cache['layers']):query=block.query_from_cache(query,kv)
  return self.readout(query[:,:,-1,:]).squeeze(-1)

def lr_at(step,total,config):
 if step<config['warmup_steps']:return config['lr']*(step+1)/config['warmup_steps']
 z=(step-config['warmup_steps'])/max(1,total-config['warmup_steps']-1)
 return config['lr']*(config['min_lr_fraction']+(1-config['min_lr_fraction'])*.5*(1+math.cos(math.pi*z)))
