"""Synthetic engineering only; no official data, no scientific score."""
import copy,hashlib,json
from pathlib import Path
import torch
from model import create_model

def main():
 torch.set_num_threads(2);torch.manual_seed(742)
 names=["fuel_rate","all_quality","coal_rate","lower_press_diff","coke_rate","upper_press_diff"]+[f"x{i}" for i in range(15)]+["spout_no"]
 raw=torch.randn(64,22);raw[:,-1]=torch.arange(64)%2
 y=torch.stack([100+2*raw[:,0],40+raw[:,1]],1)
 fit={"raw22":raw,"targets":y,"fit_units":y.mean(0),"feature_names":names}
 m=create_model(fit,{"phase":"main"});checks=[]
 assert torch.equal(m(raw),y.mean(0).expand(64,-1));checks.append("initial FIT target mean exact")
 assert torch.equal(m(raw[:7]),m(raw)[:7]);checks.append("query grouping exact initial")
 opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=.001)
 for _ in range(3):
  opt.zero_grad();m.loss_terms(raw,y,"main","M")["loss"].backward();opt.step()
 before=m(raw).detach().clone();m.set_phase("pair");assert torch.equal(before,m(raw));checks.append("phase transition complete function exact")
 assert not any(p.requires_grad for p in m.main.parameters()) and all(p.requires_grad for p in m.pairs.parameters());checks.append("main physically frozen pair enabled")
 a=copy.deepcopy(m);b=copy.deepcopy(m);assert torch.equal(a(raw),b(raw));checks.append("P/C same initial function")
 with torch.no_grad():
  a.pairs.weights[-1].normal_(0,.1);a.pairs.biases[-1].normal_(0,.02)
 comp=a.components(raw);explicit=torch.tensor(0.)
 for k,t in enumerate(a.pair_targets):
  for j in a.pair_indices[k]:explicit+=(comp["centered_main"][:,t,j]*comp["normalized_pairs"][:,k]).mean().abs()
 lc=a.loss_terms(raw,y,"pair","C");lp=a.loss_terms(raw,y,"pair","P")
 assert torch.allclose(lc["clarity"],explicit,atol=1e-9)
 assert torch.allclose(lc["loss"],lp["loss"]+.1*explicit,atol=1e-8);checks.append("clarity equals explicit marginal product formula")
 g=torch.autograd.grad(lc["clarity"],tuple(a.pairs.parameters()),allow_unused=True)
 assert any(v is not None and v.abs().sum()>0 for v in g);checks.append("nonzero clarity pair gradient after actual synthetic motion")
 state=copy.deepcopy(a.state_dict());c=create_model(fit,{"phase":"main"});c.load_state_dict(state);c.set_phase("pair")
 assert torch.equal(a(raw),c(raw));checks.append("state/load/phase saved prediction exact")
 d=copy.deepcopy(c);snap=copy.deepcopy(d.state_dict());_ = d(raw[:11]);assert all(torch.equal(snap[k],d.state_dict()[k]) for k in snap);checks.append("query decode does not update state")
 try:d.loss_terms(raw,y,"main","M");raise AssertionError("bad phase admitted")
 except ValueError:pass
 checks.append("phase mismatch fails closed")
 r={"pass":True,"checks":checks,"engineering_only":True,"official_data_read":False,"scientific_updates":0,"synthetic_updates":3,"model_sha256":hashlib.sha256((Path(__file__).parent/'model.py').read_bytes()).hexdigest(),"diagnostics":a.diagnostics(raw)}
 out=Path(__file__).parent.parent/'actor'/'MODEL_TINY_CHECKS.json';out.write_text(json.dumps(r,indent=2),encoding='utf-8');(Path(__file__).parent/"TINY_CHECKS.json").write_text(json.dumps(r,indent=2),encoding="utf-8");print(json.dumps(r,indent=2))
if __name__=="__main__":main()
