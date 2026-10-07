"""Tiny history-replay controller for transformer structure proposals."""
import copy,hashlib,json
from pathlib import Path
import numpy as np
STATUS='single_selection_oof_transformer_v21'
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
class Controller:
 def __init__(self,state=None,seed=20261005):
  self.s=copy.deepcopy(state) if state else {'status':STATUS,'step':0,'obs':[],'seed':seed};self.r=np.random.default_rng() if state else np.random.default_rng(seed)
  if state:self.r.bit_generator.state=self.s['rng']
 def h(self):return sha({k:v for k,v in self.s.items() if k!='rng'})
 def propose(self,seg,n=2):
  before=self.h();valid=[r for r in self.s['obs'] if r.get('observed') and r.get('gain') is not None];elite=max(valid,key=lambda r:float(np.mean(r['gain'])) if r.get('gain') is not None else -1e9) if valid else None;out=[]
  for j in range(n):
   base=copy.deepcopy(elite['spec']) if elite else {'feature_top_k':14,'embed_dim':16,'heads':2,'head_width':48,'lr':.002,'gate_lr':.02}
   if elite:
    base['feature_top_k']=int(np.clip(base['feature_top_k']+int(self.r.choice([-2,-1,0,1,2])),6,20));base['head_width']=int(self.r.choice([32,48,64,96]));base['embed_dim']=int(self.r.choice([8,16,24]));base['lr']=float(np.clip(base['lr']*np.exp(self.r.normal(0,.3)),.0005,.008));base['gate_lr']=float(np.clip(base['gate_lr']*np.exp(self.r.normal(0,.3)),.005,.08));base['proposal_mode']='feedback_mutation'
   else:base['proposal_mode']='seed_exploration'
   aid=sha({'status':STATUS,'segment':seg,'slot':j,'state_before':before,'spec':base});out.append({'status':STATUS,'segment':seg,'slot':j,'state_before':before,'action_id':aid,'spec':base})
  return out
 def observe(self,rows,seg):self.s['obs'].extend(copy.deepcopy(rows));self.s['step']=seg+1;self.s['last_action_ids']=[r['action_id'] for r in rows];self.s['rng']=copy.deepcopy(self.r.bit_generator.state)
 def save(self,p):Path(p).write_text(json.dumps(self.s,indent=2),encoding='utf-8')
 @classmethod
 def load(cls,p):return cls(json.loads(Path(p).read_text(encoding='utf-8')))
