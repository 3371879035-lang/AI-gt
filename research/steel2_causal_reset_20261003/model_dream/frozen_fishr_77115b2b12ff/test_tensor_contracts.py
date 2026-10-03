"""Generated forward/derivative/persistence contracts only. No fit or optimizer step."""
import importlib.util,pathlib,json,tempfile
P=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('gradient_variance',P/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
t=m.torch;np=m.np;m.guard();t.manual_seed(19)
n=32;z=t.randn(n,4,dtype=t.float64);net=m.Net(4);hidden=net.features(z);v=net.head(hidden);p=t.linspace(80,140,n,dtype=t.float64);y=p+t.linspace(-8,12,n,dtype=t.float64);scale=7.;center=110.;raw=p+v[:,0]*(p-center)+scale*v[:,1]
analytic=m.gradient_rows(hidden,raw,p,y,center,scale);reference=[]
for i in range(n):
 loss=t.sqrt((raw[i].clamp(min=1e-6)-y[i]).square()+1.)/scale
 gw,gb=t.autograd.grad(loss,(net.head.weight,net.head.bias),retain_graph=True)
 reference.append(t.cat((gw,gb[:,None]),dim=1).reshape(-1))
error=float((analytic-t.stack(reference)).abs().max());assert error<1e-12
# Fixed normalizer; finite mixed derivative reaches body at exact zero head.
groups=t.tensor([0]*16+[1]*16);var=m.gradient_variances(analytic,groups);normalizer=max(float(var.detach().mean())**2,1e-8);penalty=m.variance_penalty(var,normalizer)
grad=t.autograd.grad(penalty,net.body[0].weight,retain_graph=True)[0];body_gradient=float(grad.norm());assert body_gradient>0
param=net.body[0].weight;k=(0,0);old=float(param[k]);eps=1e-5
values=[]
for sign in [-1,1]:
 with t.no_grad():param[k]=old+sign*eps
 h=net.features(z);v=net.head(h);r=p+v[:,0]*(p-center)+scale*v[:,1]
 values.append(float(m.variance_penalty(m.gradient_variances(m.gradient_rows(h,r,p,y,center,scale),groups),normalizer)))
with t.no_grad():param[k]=old
fd=(values[1]-values[0])/(2*eps);mixed_error=abs(fd-float(grad[k]));assert mixed_error<1e-6
# Detached regularizer adds no gradient, independent of statistic value.
h=net.features(z);v=net.head(h);raw=p+v[:,0]*(p-center)+scale*v[:,1];base=(raw-y).abs().mean()/center;pen=m.variance_penalty(m.gradient_variances(m.gradient_rows(h,raw,p,y,center,scale),groups),normalizer)
a=t.autograd.grad(base,net.head.weight,retain_graph=True)[0];b=t.autograd.grad(base+.01*pen.detach(),net.head.weight)[0];assert t.equal(a,b)
# Fresh in-process weights-only load of generated state, no learned checkpoint.
x=np.c_[np.linspace(0,1,n),np.array([0]*16+[1]*16)];prep=m.Prep(x,['numeric','spout_no']);model=m.Model({**m.FIXED,'arm':'aligned'},prep,110.,7.,m.Net(prep.transform(x).shape[1]));parent=np.c_[np.ones(n)*50,p.numpy()]
assert np.array_equal(model.predict(x,parent),parent)
with tempfile.TemporaryDirectory(dir=P) as td:
 path=pathlib.Path(td)/'generated.pt';model.save(path);restored=m.Model.load(path);assert np.array_equal(restored.predict(x,parent),parent)
report=dict(status='GENERATED_FORWARD_DERIVATIVE_ONLY',analytic_head_gradient_maxabs=error,mixed_derivative_maxabs=mixed_error,initial_body_statistic_gradient_norm=body_gradient,detach_primary_gradient_exact=True,identity_and_Iron_exact=True,same_process_generated_cold_exact=True,actual_fits=0,synthetic_optimizer_updates=0,fresh_child='DEFERRED',originalworker_selection_refit='DEFERRED',minimum_free_gib=m.free())
(P/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
