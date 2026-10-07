"""Bounded synthetic thirteen-teacher fixture; no actual artifact loads."""
from pathlib import Path
import tempfile,json,hashlib
import sobolev_component as s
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
def main():
    np=s.np;torch=s.torch;s.guard();rng=np.random.default_rng(8);x=rng.normal(size=(64,4));x[:,3]=np.arange(64)%3
    names=['a','b','c','spout_no'];p=np.column_stack([np.full(64,500.),np.full(64,100.)]);y=p.copy();y[:,1]+=2*x[:,0]
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as rawdir:
        folder=Path(rawdir);fit=list(range(48));query=list(range(48,64));warm=entries(folder/'select',fit,names)
        config=dict(arm='sobolev',width=16,layers=2,pretrain_epochs=2,max_epochs=3,patience=2,batch_size=16,warm_entries=warm,fit_idx=fit,query_idx=query)
        teacher=s.Teacher.from_entries(config,names);q=torch.tensor(x[:4],dtype=torch.float64,requires_grad=True)
        value=teacher(q);gradient=torch.autograd.grad(value.sum(),q)[0]
        plus=q.detach().clone();minus=q.detach().clone();plus[0,0]+=1e-6;minus[0,0]-=1e-6
        fd=(teacher(plus)[0]-teacher(minus)[0])/2e-6
        assert abs(float((fd-gradient[0,0]).detach()))<1e-7
        assert all(not v.requires_grad for v in teacher.parameters())
        prep=s.Prep(x[:48],names);component_scale=float(teacher(torch.tensor(x[:48],dtype=torch.float64)).mean())
        torch.manual_seed(7);net=s.Student(prep.output_dim,{**s.DEFAULTS,**config}).double();model=s.Model(prep,net,teacher,{**s.DEFAULTS,**{k:v for k,v in config.items() if k in s.DEFAULTS}},component_scale)
        net.head.weight.data.fill_(.02);raw=torch.tensor(x[:4],dtype=torch.float64,requires_grad=True)
        prediction=model.component(raw);derivative=torch.autograd.grad(prediction.sum(),raw,create_graph=True)[0][:,prep.numeric]
        objective=derivative.square().mean();g=torch.autograd.grad(objective,net.head.weight)[0][0,0]
        old=float(net.head.weight[0,0]);epsilon=1e-6
        def cost():
            rr=torch.tensor(x[:4],dtype=torch.float64,requires_grad=True);vv=model.component(rr)
            return torch.autograd.grad(vv.sum(),rr,create_graph=True)[0][:,prep.numeric].square().mean()
        with torch.no_grad():net.head.weight[0,0]=old+epsilon
        v1=cost().detach()
        with torch.no_grad():net.head.weight[0,0]=old-epsilon
        v2=cost().detach()
        with torch.no_grad():net.head.weight[0,0]=old
        assert abs(float(((v1-v2)/(2*epsilon)-g).detach()))<1e-6
        selected=s.fit_predict(config,x[:48],y[:48],p[:48],x[48:],p[48:],names,7,selection_y=y[48:])
        assert np.array_equal(selected['prediction'][:,0],p[48:,0]);assert np.isfinite(selected['prediction']).all()
        ownfit=list(range(56));refit_config={**config,'warm_entries':entries(folder/'refit',ownfit,names),'fit_idx':ownfit,'query_idx':list(range(56,64))}
        final=s.fit_predict(refit_config,x[:56],y[:56],p[:56],x[56:],p[56:],names,7,selected_settings=selected['selected_settings'])
        assert final['diagnostics']['fit_rows']==56 and final['diagnostics']['teacher_members']==13
        saved=folder/'student.pt';final['model'].save(saved);cold=s.Model.load(saved)
        assert np.array_equal(cold.predict(x[56:],p[56:]),final['prediction'])
        altered={**config,'fit_idx':fit[::-1]}
        try:s.Teacher.from_entries(altered,names)
        except ValueError:pass
        else:raise AssertionError('Wrong teacher fit accepted')
        altered={**config,'query_idx':[0]}
        try:s.Teacher.from_entries(altered,names)
        except ValueError:pass
        else:raise AssertionError('Query overlap accepted')
        q0=torch.tensor(x[:4],dtype=torch.float64,requires_grad=True);val=final['model'].component(q0)
        dg=torch.autograd.grad(val.sum(),q0)[0]
        assert torch.equal(dg[:,3],torch.zeros(4,dtype=torch.float64))
    report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=9,teacher_fixture_count=13,real_models_labels_data_loaded=False,
        source_sha256=hashlib.sha256((Path(__file__).parent/'sobolev_component.py').read_bytes()).hexdigest(),benefit_established=False)
    (Path(__file__).parent/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report))
if __name__=='__main__':main()
