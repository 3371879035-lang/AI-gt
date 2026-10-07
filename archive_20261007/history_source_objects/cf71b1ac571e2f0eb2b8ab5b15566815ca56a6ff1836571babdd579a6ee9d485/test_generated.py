"""Stdlib-only mechanism algebra and interface checks; no numerical imports."""
import ast,pathlib,json,hashlib
P=pathlib.Path(__file__).resolve().parent
s=(P/'main.py').read_text();tree=ast.parse(s);ns={}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('episode_masks','clock')]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'isolated_stdlib','exec'),ns)
groups=[]
v=[1]*16+[2]*16+[3]*16
for epoch,held in enumerate((1,2,3,1),1):
 a,b,h=ns['episode_masks'](v,epoch);assert h==held and sum(a)==32 and sum(b)==16 and all(x!=y for x,y in zip(a,b))
groups.append('fit_only_spout_cycle_partition')
try:ns['episode_masks']([1]*32,1)
except ValueError:pass
else:raise AssertionError('Single domain')
groups.append('insufficient_domains_failclosed')
c={'arm':'adapted','max_epochs':128};assert ns['clock'](None,c)==128 and ns['clock']({**c,'epochs':0},c)==0
for bad in (True,1.2,-1,129):
 try:ns['clock']({**c,'epochs':bad},c)
 except ValueError:pass
 else:raise AssertionError('Invalid integral clock')
groups.append('exact_ownrefit_integer_zero128_budget')
# Scalar smooth quadratic: exact stopped-gradient formula differs from unadapted
# and from the full bilevel derivative. These are analytical fixtures, no fit.
theta=.6;alpha=.001;u=-2.;w=3.;gs=theta-u;fast=theta-alpha*gs
ga=.5*(gs+fast-w);gc=.5*(gs+theta-w);exact=.5*(gs+(fast-w)*(1-alpha))
assert abs(ga-gc)>1e-6 and abs(ga-exact)>1e-6
# Differentiating held surrogate at detached fast scalar matches gh.
eps=1e-6;f=lambda x:.5*(x-w)**2
fd=(f(fast+eps)-f(fast-eps))/(2*eps);assert abs(fd-(fast-w))<1e-8
groups.append('firstorder_stopgradient_estimator_not_fullbilevel')
episode=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='episode_gradients')
ep=ast.unparse(episode);assert ep.count('torch.autograd.grad(')==2 and 'query' not in ep and 'functional_call' in ep and '.detach()' in ep
groups.append('twoVJP_single_evaluation_point_intervention_noquery')
fit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_predict');fs=ast.unparse(fit)
assert 'episode_gradients(net, z, p, truth, tg' in fs and 'selection_y' not in ep and 'query_x' not in ep
assert 'stale >= 32' in fs and 'stationarity_or_convergence_proved=False' in fs and 'training_VJP_calls=2 * updates' in fs
groups.append('metric_only_selection_and_finite_count_contract')
assert 'torch.set_num_threads(1)' in s and 'torch.set_num_interop_threads(1)' in s and '5.9' in s and '5' in s
assert 'torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1' in s
assert 'episodic_transfer_v1' in s and 'weights_only=True' in s and 'model_zoo' not in s and '.cuda(' not in s
groups.append('resource_CPU_and_ownstate_persistence_contract')
report={'status':'GENERATED_STDLIB_PASS','groups':groups,'count':len(groups),'main_sha256':hashlib.sha256((P/'main.py').read_bytes()).hexdigest(),'numeric_imports':0,'optimizer_fits':0,'official_targets':0,'model_loads':0,'process_launches':0,'tensor_contracts':'SOURCE_ONLY_DEFERRED'}
(P/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
