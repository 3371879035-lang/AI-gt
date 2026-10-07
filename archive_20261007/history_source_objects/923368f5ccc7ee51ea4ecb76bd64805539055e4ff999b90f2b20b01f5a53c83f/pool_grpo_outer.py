from __future__ import annotations
import os,json,random,hashlib,zipfile,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
ROOT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\grpo_pool_outer_v1'); D=Path(r'D:\AI+钢铁1'); SEED=260927

def wmape(p,y): return np.abs(p-y).sum(0)/np.abs(y).sum(0)
def agg(a,mode):
 if mode==0:return np.median(a,axis=0)
 if mode==1:return np.mean(a,axis=0)
 q=np.sort(a,axis=0); return np.mean(q[1:-1],axis=0)
def load_dev(d):
 p=np.load(D/f'HANDOVER_SUBMIT/02_code_materials/E235_DEV_YARDSTICK/E235_dev{d}.npz',allow_pickle=True); base=p['pred'].astype(float); truth=p['truth'].astype(float)
 iron=np.stack([np.load(f,allow_pickle=True)['iron'].astype(float) for f in sorted((D/'research/pool_iron_folds32').glob(f'*__dev{d}.npz'))])
 time=np.stack([np.load(f,allow_pickle=True)['time'].astype(float) for f in sorted((D/'research/poolT_folds').glob(f't_*__dev{d}.npz'))])
 return base,truth,iron,time
def pred(a,I,T,B):
 q=B.copy(); q[:,0]=agg(I[list(a[0])],a[2]); q[:,1]=agg(T[list(a[1])],a[3]); return q
def sample(piI,piT,piM,rng):
 def draw(p,n):
  out=[]; p=np.nan_to_num(p.copy(),nan=1.0,posinf=1.0,neginf=0.0); p=np.maximum(p,1e-12)
  for _ in range(n):
   j=int(rng.choice(len(p),p=p/p.sum())); out.append(j); p[j]=0
  return tuple(out)
 pm=np.nan_to_num(np.asarray(piM,float),nan=1/3,posinf=1/3,neginf=0.0); pm=np.maximum(pm,1e-12); pm=pm/pm.sum()
 return (draw(piI,4),draw(piT,4),int(rng.choice(3,p=pm)),int(rng.choice(3,p=pm)))
def logp(li,lt,lm,a):
 def lp(l,ids):
  z=l.clone(); s=0.
  for j in ids: s=s+torch.log_softmax(z,0)[j]; z[j]=-torch.inf
  return s
 return lp(li,a[0])+lp(lt,a[1])+lp(lm,(a[2],a[3]))
def main():
 B,Y,I,T=load_dev(0); base=wmape(B,Y); nI,nT=len(I),len(T); li=torch.nn.Parameter(torch.zeros(nI)); lt=torch.nn.Parameter(torch.zeros(nT)); lm=torch.nn.Parameter(torch.zeros(3)); ref=[x.detach().clone() for x in (li,lt,lm)]; opt=torch.optim.Adam([li,lt,lm],lr=.02); rng=np.random.default_rng(SEED); rec=[]
 for it in range(12):
  with torch.no_grad():
   for v in (li,lt,lm): v.clamp_(-8,8)
  acts=[sample(torch.softmax(li,0).detach().numpy(),torch.softmax(lt,0).detach().numpy(),torch.softmax(lm,0).detach().numpy(),rng) for _ in range(8)]
  def one(a):
   q=pred(a,I,T,B); g=base-wmape(q,Y); return {'action':a,'wmape':wmape(q,Y).tolist(),'gain':g.tolist(),'reward':float(min(g)+.25*g.mean())}
  with ThreadPoolExecutor(max_workers=20) as ex: outs=list(ex.map(one,acts))
  rr=torch.tensor([o['reward'] for o in outs]); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-8); old=torch.stack([logp(li,lt,lm,a).detach() for a in acts]); new=torch.stack([logp(li,lt,lm,a) for a in acts]); ratio=torch.exp(new-old); clip=ratio.clamp(.8,1.2); kl=sum(torch.sum(torch.softmax(v,0)*(torch.log_softmax(v,0)-torch.log_softmax(r,0))) for v,r in zip((li,lt,lm),ref)); loss=-(torch.minimum(ratio*adv.detach(),clip*adv.detach())).mean()+.02*kl-.005*sum(torch.distributions.Categorical(logits=v).entropy() for v in (li,lt,lm)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([li,lt,lm],1.0); opt.step();
  with torch.no_grad():
   [v.nan_to_num_(nan=0.0,posinf=8.0,neginf=-8.0) for v in (li,lt,lm)]
  rec.append({'iteration':it,'trials':outs,'advantages':adv.tolist(),'loss':float(loss.detach()),'kl':float(kl.detach())}); print(json.dumps({'it':it,'best':max(o['reward'] for o in outs),'mean':float(rr.mean())},ensure_ascii=False),flush=True)
 action=(tuple(torch.topk(li,4).indices.tolist()),tuple(torch.topk(lt,4).indices.tolist()),int(torch.argmax(lm)),int(torch.argmax(lm)))
 outs=[]
 for d in range(3):
  B,Y,I,T=load_dev(d); g=wmape(B,Y)-wmape(pred(action,I,T,B),Y); outs.append({'dev':d,'wmape_base':wmape(B,Y).tolist(),'wmape_candidate':wmape(pred(action,I,T,B),Y).tolist(),'gain_vs_e235':g.tolist(),'both_positive':bool(np.all(g>1e-5))})
 allpass=all(o['both_positive'] for o in outs)
 result={'schema':'model_led_grpo_pool_outer_v1','status':'COMPLETED_OUTER_GATE' if allpass else 'COMPLETED_NO_CANDIDATE','selection_fold':'dev0','selected_action':{'iron_indices':action[0],'time_indices':action[1],'iron_mode':action[2],'time_mode':action[3]},'selection_base_wmape':base.tolist(),'iterations':rec,'outer':outs,'all_three_dual_positive':allpass,'official_feedback_used':False,'test_labels_used':False,'candidate_zip_created':False,'selection_bias_note':'Policy trained on dev0 full validation rows from prior local yardstick; dev1/dev2 checked only after freeze. This is a research proxy, not pristine nested OOF.'}
 (ROOT/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); (ROOT/'REFLECTION.json').write_text(json.dumps({'schema':'model_led_segment_reflection_v1','method':'grpo_pool_outer_v1','status':result['status'],'decision':'STOP_IF_NOT_ALL_THREE_DUAL_POSITIVE','selected_action':result['selected_action'],'outer':outs,'why':'Policy searched both iron and time expert nodes plus aggregation topology using group-relative dual gains. Any failure blocks submission.'},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'selected_action':result['selected_action'],'outer':outs},ensure_ascii=False))
if __name__=='__main__':main()
