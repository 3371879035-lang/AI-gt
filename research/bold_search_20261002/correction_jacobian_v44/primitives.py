"""Numerical field-matrix LoRA primitive; no dataset or full-model training."""
import torch
from torch import nn

class FieldMatrixUpdate(nn.Module):
    """W uses [field,input,output]; delta is transpose(B @ A)."""
    def __init__(self,weight,mode='learned_factor',rank=2):
        super().__init__()
        if weight.ndim!=3 or min(weight.shape[1:])<=rank or rank!=2:
            raise ValueError('Fixed rank2, batched genuine hidden matrix')
        if mode not in ('learned_factor','fixed_factor','full_delta'):raise ValueError('Unknown update')
        self.register_buffer('base',weight.detach().clone());self.mode=mode;self.rank=rank
        fields,inputs,outputs=weight.shape
        if mode=='full_delta':
            self.delta=nn.Parameter(torch.zeros_like(weight))
        else:
            # Gaussian paper initialization, one per field; alpha/r=1 fixed.
            self.A=nn.Parameter(torch.randn(fields,rank,inputs,dtype=weight.dtype)/inputs**.5,
                                requires_grad=mode=='learned_factor')
            self.B=nn.Parameter(torch.zeros(fields,outputs,rank,dtype=weight.dtype))

    def update(self):
        return self.delta if self.mode=='full_delta' else (self.B@self.A).transpose(1,2)

    def weight(self):return self.base+self.update()

    def forward(self,hidden):return torch.einsum('bfh,fhk->bfk',hidden,self.weight())

def checks():
    import io
    torch.set_num_threads(1);torch.manual_seed(41)
    w=torch.randn(3,8,8,dtype=torch.float64);x=torch.randn(5,3,8,dtype=torch.float64)
    model=FieldMatrixUpdate(w)
    assert torch.equal(model(x),torch.einsum('bfh,fhk->bfk',x,w))
    initial_zero_exact=True
    with torch.no_grad():model.B.normal_()
    expected=torch.einsum('bfh,fhk->bfk',x,w)+torch.einsum('bfi,fri,for->bfo',x,model.A,model.B)
    assert torch.allclose(model(x),expected,rtol=1e-13,atol=1e-13)
    formula=True
    assert all(torch.linalg.matrix_rank(d).item()<=2 for d in model.update())
    rank=True
    model=FieldMatrixUpdate(w);original=model.base.clone()
    model(x).square().sum().backward()
    assert torch.equal(model.A.grad,torch.zeros_like(model.A.grad)) and model.B.grad.abs().sum()>0
    assert model.base.grad is None
    with torch.no_grad():model.B.add_(model.B.grad,alpha=-.001)
    model.zero_grad();model(x).square().sum().backward()
    assert model.A.grad.abs().sum()>0
    optimizer=torch.optim.SGD(model.parameters(),lr=.001);optimizer.step()
    assert torch.equal(model.base,original)
    gradients=True
    fixed=FieldMatrixUpdate(w,'fixed_factor');a=fixed.A.clone()
    fixed(x).square().sum().backward();torch.optim.SGD(fixed.parameters(),lr=.001).step()
    assert fixed.A.grad is None and torch.equal(a,fixed.A)
    fixed_control=True
    separate=FieldMatrixUpdate(w);before=separate(x).detach()
    with torch.no_grad():separate.B[0].fill_(.1)
    assert torch.equal(separate(x)[:,1:],before[:,1:]) and not torch.equal(separate(x)[:,0],before[:,0])
    separation=True
    stream=io.BytesIO();torch.save(model.state_dict(),stream);stream.seek(0)
    reloaded=FieldMatrixUpdate(w);reloaded.load_state_dict(torch.load(stream,weights_only=True))
    assert torch.equal(model(x),reloaded(x)) and torch.equal(model.base,reloaded.base)
    save_load=True
    joined=torch.cat([model(x[i:i+1]) for i in range(len(x))])
    assert torch.allclose(model(x),joined,rtol=1e-13,atol=1e-13)
    full=FieldMatrixUpdate(w,'full_delta')
    assert torch.equal(full(x),torch.einsum('bfh,fhk->bfk',x,w))
    groups_and_full_control=True
    return dict(passed=True,numerical_checks=8,initial_zero_exact=initial_zero_exact,formula=formula,
        rank_bound=rank,actual_factor_gradients_and_frozen_base=gradients,fixed_A_control=fixed_control,
        field_separation=separation,save_load=save_load,query_group_and_full_delta_control=groups_and_full_control,
        official_FIT_not_read=True,full_expert_model_not_implemented=True,no_training_or_freeze=True)

if __name__=='__main__':
    from pathlib import Path
    from common import write,sha
    value=checks();value['source_sha256']=sha(__file__)
    write(Path(__file__).resolve().parent/'FACTOR_ADAPTATION_PRIMITIVE_GATE.json',value)
    print(value)
