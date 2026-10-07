"""Numerical-only per-field matrix gradient geometry; no official data reader.

Borrow the matrix Shampoo equation; use explicit per-field AdaGrad norm grafting.
This is an online second-moment preconditioner, not an exact Hessian or Fisher.
"""
import copy
import torch

def inverse_fourth_root(a):
    if a.ndim<2 or a.shape[-1]!=a.shape[-2] or not torch.isfinite(a).all():
        raise ValueError('Finite square matrix required')
    values,vectors=torch.linalg.eigh((a+a.transpose(-1,-2))*.5)
    if torch.any(values<=0):raise ValueError('Positive definite metric required')
    return (vectors*values.pow(-.25).unsqueeze(-2))@vectors.transpose(-1,-2)

class MatrixGradientMetric:
    def __init__(self,shape,mode='grafted',matrix_eps=1e-12,diagonal_eps=1e-8):
        if len(shape)!=3 or min(shape)<1 or mode not in ('diagonal','matrix','grafted'):
            raise ValueError('Explicit [field,input,output] metric')
        if matrix_eps<=0 or diagonal_eps<=0:raise ValueError('Positive numerical stabilization')
        f,i,o=shape;self.shape=tuple(shape);self.mode=mode
        self.matrix_eps=float(matrix_eps);self.diagonal_eps=float(diagonal_eps)
        self.left=torch.eye(i,dtype=torch.float64).repeat(f,1,1)*matrix_eps
        self.right=torch.eye(o,dtype=torch.float64).repeat(f,1,1)*matrix_eps
        self.diagonal=torch.zeros(shape,dtype=torch.float64);self.steps=0

    @torch.no_grad()
    def direction(self,gradient):
        if tuple(gradient.shape)!=self.shape or not torch.isfinite(gradient).all():
            raise ValueError('Metric accepts only finite matching FIT gradients')
        g=gradient.detach().to(torch.float64)
        self.left.add_(g@g.transpose(-1,-2));self.right.add_(g.transpose(-1,-2)@g)
        self.diagonal.add_(g.square());self.steps+=1
        diagonal=g/(self.diagonal.sqrt()+self.diagonal_eps)
        if self.mode=='diagonal':return diagonal.to(gradient.dtype)
        direction=inverse_fourth_root(self.left)@g@inverse_fourth_root(self.right)
        if self.mode=='grafted':
            dnorm=diagonal.square().sum((-1,-2),keepdim=True).sqrt()
            pnorm=direction.square().sum((-1,-2),keepdim=True).sqrt()
            # Each positive definite transform maps a nonzero matrix to nonzero.
            scale=torch.where(pnorm>0,dnorm/pnorm.clamp_min(torch.finfo(torch.float64).tiny),torch.zeros_like(pnorm))
            direction=direction*scale
        if not torch.isfinite(direction).all():raise ValueError('Nonfinite preconditioned direction')
        return direction.to(gradient.dtype)

    def state_dict(self):
        return dict(shape=self.shape,mode=self.mode,matrix_eps=self.matrix_eps,diagonal_eps=self.diagonal_eps,
            left=self.left.clone(),right=self.right.clone(),diagonal=self.diagonal.clone(),steps=self.steps)

    def load_state_dict(self,state):
        if tuple(state['shape'])!=self.shape or state['mode']!=self.mode or state['matrix_eps']!=self.matrix_eps or state['diagonal_eps']!=self.diagonal_eps:
            raise ValueError('Metric state schema mismatch')
        for key in ('left','right','diagonal'):
            value=state[key]
            if value.shape!=getattr(self,key).shape or not torch.isfinite(value).all():raise ValueError('Invalid state')
            setattr(self,key,value.clone())
        self.steps=int(state['steps'])

def numerical_checks():
    torch.set_num_threads(1);torch.manual_seed(41242)
    g=torch.randn(2,3,4,dtype=torch.float64)
    # 1. Spectral fourth-root residual and fail-closed non-PD input.
    a=torch.randn(2,3,3,dtype=torch.float64);a=a@a.transpose(-1,-2)+.01*torch.eye(3)
    root=inverse_fourth_root(a)
    assert torch.allclose(root@root@root@root@a,torch.eye(3,dtype=torch.float64).expand(2,3,3),atol=1e-10,rtol=1e-10)
    try:inverse_fourth_root(torch.zeros(2,2));raise AssertionError('Non-PD accepted')
    except ValueError:pass
    # 2. Correct row-major Kronecker orientation, including non-square gradients.
    l=inverse_fourth_root(a)[0];b=torch.randn(4,4,dtype=torch.float64);b=b@b.T+.02*torch.eye(4)
    r=inverse_fourth_root(b)
    assert torch.allclose((l@g[0]@r).flatten(),torch.kron(l.contiguous(),r.T.contiguous())@g[0].flatten(),atol=1e-12)
    # 3. Online statistics use actual summed gradients, not EMA or Hessian.
    metric=MatrixGradientMetric(g.shape);initial=metric.state_dict();metric.direction(g);metric.direction(2*g)
    assert torch.allclose(metric.left,initial['left']+g@g.transpose(-1,-2)+4*g@g.transpose(-1,-2),atol=1e-12,rtol=1e-12)
    assert torch.equal(metric.diagonal,g.square()+4*g.square())
    # 4. The positive graft scales preserve exactly each diagonal-control norm.
    d=MatrixGradientMetric(g.shape,'diagonal').direction(g)
    p=MatrixGradientMetric(g.shape,'grafted').direction(g)
    assert torch.allclose(d.norm(dim=(-1,-2)),p.norm(dim=(-1,-2)),atol=1e-12,rtol=1e-12)
    # 5. Correlations rotate actual direction; grafted direction remains descent.
    assert float((d-p).norm())>.01
    assert torch.all((g*p).sum((-1,-2))>0)
    # 6. Zero/duplicate/rank-deficient gradients give finite directions.
    zero=MatrixGradientMetric(g.shape);assert torch.equal(zero.direction(torch.zeros_like(g)),torch.zeros_like(g))
    duplicate=g.clone();duplicate[:,:,1]=duplicate[:,:,0]
    assert torch.isfinite(zero.direction(duplicate)).all()
    # 7. Fields are separate metrics, not a preconditioner across field identity.
    first=MatrixGradientMetric(g.shape).direction(g)
    perm=MatrixGradientMetric(g.shape).direction(g.flip(0)).flip(0)
    assert torch.equal(first,perm)
    altered=g.clone();altered[1]*=9
    assert torch.equal(first[0],MatrixGradientMetric(g.shape).direction(altered)[0])
    # 8. State round-trip/continuation exact; neither inputs nor saved states mutated.
    saved=copy.deepcopy(metric.state_dict());fresh=MatrixGradientMetric(g.shape);fresh.load_state_dict(saved)
    before=g.clone();assert torch.equal(metric.direction(g),fresh.direction(g));assert torch.equal(before,g)
    assert saved['steps']==2 and fresh.steps==3
    return dict(passed=True,numerical_checks=8,spectral_residual=True,Kronecker_orientation=True,
        online_statistics=True,per_field_graft_norm=True,actual_direction_rotation_and_descent=True,
        zero_and_rank_deficiency=True,field_separation=True,state_roundtrip=True,
        official_FIT_not_read=True,full_model_not_implemented=True,no_training_or_freeze=True)

if __name__=='__main__':
    from common import ROOT,write,sha
    result=numerical_checks();result['source_sha256']=sha(__file__)
    write(ROOT/'KRONECKER_GRADIENT_PRIMITIVE_GATE.json',result);print(result)
