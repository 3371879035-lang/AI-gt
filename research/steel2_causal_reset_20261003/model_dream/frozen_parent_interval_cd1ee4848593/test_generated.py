"""Stdlib-generated algebra/source contracts, not a numerical Torch training test."""
import ast,hashlib,json,math,pathlib,random
H=pathlib.Path(__file__).resolve().parent;rng=random.Random(6071);floor=1e-6
def raw(p,d,b,center,scale):return p+d*(p-center)+scale*b
def endpoint(p,d,b,y,c,s):return max(abs(max(raw(p*.99,d,b,c,s),floor)-y),abs(max(raw(p*1.01,d,b,c,s),floor)-y))
groups=[];worst_error=0.;negative=0;clipped=0
for _ in range(2000):
    p=rng.uniform(1,200);d=rng.uniform(-4,4);b=rng.uniform(-20,20);y=rng.uniform(1,200);c=rng.uniform(5,160);s=rng.uniform(.1,30)
    e=endpoint(p,d,b,y,c,s);grid=max(abs(max(raw(p*(.99+.02*j/100),d,b,c,s),floor)-y) for j in range(101));worst_error=max(worst_error,abs(e-grid));assert abs(e-grid)<1e-10
    negative+=int(1+d<0);clipped+=int(min(raw(p*.99,d,b,c,s),raw(p*1.01,d,b,c,s))<floor)
groups.append(dict(name='affine_clipped_interval_endpoint_exactness',generated_cases=2000,negative_slopes=negative,clipped_cases=clipped,max_grid_error=worst_error))
max_identity=0.
for _ in range(1000):
    p=rng.uniform(1,200);c=rng.uniform(1,200);s=rng.uniform(1,40);max_identity=max(max_identity,abs(raw(p,0.,0.,c,s)-p));assert raw(p,0.,0.,c,s)==p
groups.append(dict(name='identity_origin_exact_scalar',max_error=max_identity))
positive=0;err=0.
for _ in range(1000):
    p=rng.uniform(10,200);d=rng.uniform(-.9,.9);b=rng.uniform(-.1,.1);y=rng.uniform(1,200);c=100.;s=10.;f=raw(p,d,b,c,s);lo=raw(p*.99,d,b,c,s);hi=raw(p*1.01,d,b,c,s)
    if min(lo,hi)>floor:
        expected=abs(f-y)+.01*p*abs(1+d);err=max(err,abs(expected-endpoint(p,d,b,y,c,s)));assert err<1e-10;positive+=1
groups.append(dict(name='unclipped_sensitivity_regularization_identity',positive_domain_cases=positive,max_error=err,clipped_domain_uses_endpoint_formula=True))
p=80.;c=100.;s=10.;d=.3;b=.1;y=40.;eps=1e-6
fd=(endpoint(p,d+eps,b,y,c,s)-endpoint(p,d-eps,b,y,c,s))/(2*eps);analytic=(p-c)+.01*p;assert abs(fd-analytic)<1e-7
groups.append(dict(name='generated_robust_slope_FD',FD_error=abs(fd-analytic),away_from_kinks=True))
source=(H/'main.py').read_text('utf-8');tree=ast.parse(source)
assert 'retrospective_parent_world_used=False' in source and 'uncertainty_estimated_from_inner_or_official=False' in source
assert 'nn.init.zeros_(self.head.weight)' in source and 'nn.init.zeros_(self.head.bias)' in source
assert 'torch.load(path,map_location=\'cpu\',weights_only=True)' in source
assert "set(config)-{'arm'}" in source
assert "slope=1+delta;epsilon=.01*p" in source
assert 'selection_y' not in source[source.index('def physical_errors'):source.index('class Model:')]
groups.append(dict(name='static_fit_boundary_and_samegraph_origin',AST_valid=True,not_dynamic_leakage_proof=True))
report=dict(status='GENERATED_STDLIB_CONTRACTS_PASS',source_sha256=hashlib.sha256((H/'main.py').read_bytes()).hexdigest(),groups=groups,official_data_or_model_loads=0,Torch_imports=0,actual_fits=0,scope='Algebra and generated-source static checks only. Separate SYNTHETIC_REPORT covers synthetic tensor backward/fit/save-load; this report does not claim them. Actual originalworker/fresh child remain deferred to root gate.')
(H/'GENERATED_TEST_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8');print(json.dumps(report,indent=2))
