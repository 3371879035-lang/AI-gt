from __future__ import annotations
import os,json,random,glob,hashlib,zipfile,csv
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\grpo_pool_v1'); D=Path(r'D:\AI+钢铁1'); PARENT=Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07'); DATA=Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz'); SEED=260927

def wmape(p,y): return np.abs(p-y).sum(0)/np.abs(y).sum(0)
def agg(a,mode):
 if mode==0:return np.median(a,axis=0)
 if mode==1:return np.mean(a,axis=0)
 q=np.sort(a,axis=0); return np.mean(q[1:-1],axis=0) if len(a)>=4 else np.mean(a,axis=0)
def load():
 z=np.load(DATA,allow_pickle=True); return z['y'].astype(float)
def load_dev(d):
 p=np.load(D/f'HANDOVER_SUBMIT/02_code_materials/E235_DEV_YARDSTICK/E235_dev{d}.npz',allow_pickle=True); vi=p['valid_idx'].astype(int); base=p['pred'].astype(float); truth=p['truth'].astype(float)
 iron=[]
 for f in sorted((D/'research/pool_iron_folds32').glob(f'*__dev{d}.npz')): iron.append(np.load(f,allow_pickle=True)['iron'].astype(float))
 time=[]
 for f in sorted((D/'research/poolT_folds').glob(f't_*__dev{d}.npz'))[:40]: time.append(np.load(f,allow_pickle=True)['time'].astype(float))
 return vi,base,truth,np.stack(iron),np.stack(time)
def action_pred(act,iron,time,base):
 ii,tt,mi,mt=act; p=base.copy(); p[:,0]=agg(iron[list(ii)],mi); p[:,1]=agg(time[list(tt)],mt); return p

def sample_action(pi_i,pi_t,pi_m,rng):
 def draw(p,n):
  out=[]; p=p.copy()
  for _ in range(n):
   q=p/p.sum(); j=int(rng.choice(len(p),p=q)); out.append(j); p[j]=0
  return tuple(out)
 return (draw(pi_i,4),draw(pi_t,4),int(rng.choice(3,p=pi_m)),int(rng.choice(3,p=pi_m)))
def logp_action(logits_i,logits_t,logits_m,act):
 def lp(logits,ids):
  z=logits.clone(); s=0.
  for j in ids:
   s=s+torch.log_softmax(z,0)[j]; z[j]=-torch.inf
  return s
 return lp(logits_i,act[0])+lp(logits_t,act[1])+lp(logits_m, (act[2],act[3]))
def main():
 y=load(); vi,base,truth,iron,time=load_dev(0); p0=np.load(PARENT/'dev0/predictions.npz',allow_pickle=True); sel=np.asarray(p0['selection_valid_idx']).astype(int); pos=np.array([int(np.where(vi==i)[0][0]) for i in sel]); B=base[pos]; Y=truth[pos]; I=iron[:,pos]; T=time[:,pos]; bwm=wmape(B,Y)
 li=torch.nn.Parameter(torch.zeros(len(iron))); lt=torch.nn.Parameter(torch.zeros(len(time))); lm=torch.nn.Parameter(torch.zeros(3)); ref=[li.detach().clone(),lt.detach().clone(),lm.detach().clone()]; opt=torch.optim.Adam([li,lt,lm],lr=.08); rng=np.random.default_rng(SEED); rec=[]
 for it in range(8):
  acts=[sample_action(torch.softmax(li,0).detach().numpy(),torch.softmax(lt,0).detach().numpy(),torch.softmax(lm,0).detach().numpy(),rng) for _ in range(4)]; outs=[]; rs=[]
  for a in acts:
   q=action_pred(a,I,T,B); g=bwm-wmape(q,Y); r=float(min(g)+.25*g.mean()); outs.append({'action':a,'wmape':wmape(q,Y).tolist(),'gain':g.tolist(),'reward':r}); rs.append(r)
  rr=torch.tensor(rs); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-8); old=torch.stack([logp_action(li,lt,lm,a).detach() for a in acts]); new=torch.stack([logp_action(li,lt,lm,a) for a in acts]); ratio=torch.exp(new-old); clip=ratio.clamp(.8,1.2); kl=sum(torch.sum(torch.softmax(v,0)*(torch.log_softmax(v,0)-torch.log_softmax(r,0))) for v,r in zip((li,lt,lm),ref)); loss=-(torch.minimum(ratio*adv.detach(),clip*adv.detach())).mean()+.02*kl-.005*sum(torch.distributions.Categorical(logits=v).entropy() for v in (li,lt,lm)); opt.zero_grad(); loss.backward(); opt.step(); rec.append({'iteration':it,'actions':outs,'advantages':adv.tolist(),'loss':float(loss.detach()),'kl':float(kl.detach()),'prob_iron':torch.softmax(li,0).detach().tolist(),'prob_time':torch.softmax(lt,0).detach().tolist(),'prob_mode':torch.softmax(lm,0).detach().tolist()})
 (ROOT/'SEARCH.json').write_text(json.dumps({'schema':'model_led_grpo_pool_ensemble_v1','selection_base_wmape':bwm.tolist(),'iterations':rec,'official_feedback_used':False,'test_labels_used':False},ensure_ascii=False,indent=2),encoding='utf-8')
 # Greedy action from frozen policy; choose distinct top 4 nodes each target and modes.
 act=(tuple(torch.topk(li,4).indices.tolist()),tuple(torch.topk(lt,4).indices.tolist()),int(torch.argmax(lm).item()),int(torch.argmax(lm).item()))
 outs=[]
 for d in range(3):
  vi,base,truth,I,T=load_dev(d); q=action_pred(act,I,T,base); g=wmape(base,truth)-wmape(q,truth); outs.append({'dev':d,'gain_vs_e235':g.tolist(),'wmape_base':wmape(base,truth).tolist(),'wmape_candidate':wmape(q,truth).tolist(),'both_positive':bool(np.all(g>1e-5))})
 allpass=all(x['both_positive'] for x in outs)
 result={'schema':'model_led_grpo_pool_ensemble_v1','status':'COMPLETED_OUTER_GATE' if allpass else 'COMPLETED_NO_CANDIDATE','selected_action':{'iron_indices':act[0],'time_indices':act[1],'iron_mode':act[2],'time_mode':act[3]},'outer':outs,'all_three_dual_positive':allpass,'candidate_zip_created':False,'official_score':None,'selection_bias_note':'Policy was updated on dev0 selection rows; outer folds were read only after policy freeze; E235 dev comparisons are local proxies, not official.'}
 if allpass:
  # Full test columns from local self-trained pools, no test labels.
  e235=np.array([[float(r[1]),float(r[2])] for r in csv.reader((D/'E235xmed18110_result.csv').read_text(encoding='utf-8-sig').splitlines()[1:])]); IF=[]
  for f in sorted((D/'research/pool_iron').glob('*.npz')): IF.append(np.load(f,allow_pickle=True)['iron'])
  TF=[]
  for f in sorted((D/'research/poolT').glob('t_*.npy'))[:40]: TF.append(np.load(f))
  q=e235.copy(); q[:,0]=agg(np.stack(IF)[list(act[0])],act[2]); q[:,1]=agg(np.stack(TF)[list(act[1])],act[3]); ids=[r.split(',')[0] for r in (D/'E235xmed18110_result.csv').read_text(encoding='utf-8-sig').splitlines()[1:]]; c='sample_id,pred_tap_iron,pred_tap_time_len\n'+''.join(f'{i},{a:.10f},{b:.10f}\n' for i,(a,b) in zip(ids,q)); csvp=ROOT/'result.csv'; csvp.write_text(c,encoding='utf-8'); zp=ROOT/'求放过_grpo_pool_bf_tap_predict_round2.zip';
  with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as zf: zf.write(csvp,'result.csv')
  result['candidate_zip_created']=True; result['zip']=str(zp); result['zip_sha256']=hashlib.sha256(zp.read_bytes()).hexdigest()
 (ROOT/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); (ROOT/'REFLECTION.json').write_text(json.dumps({'schema':'model_led_segment_reflection_v1','method':'grpo_pool_ensemble_v1','status':result['status'],'decision':'STOP_IF_NOT_ALL_THREE_DUAL_POSITIVE','selected_action':result['selected_action'],'outer':outs,'why':'The policy sampled expert nodes and aggregation graph, then updated from group-relative dual-target train-only gains. No official labels or test labels were used.'},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__': main()
