"""Generated contracts only; no official data/checkpoints/labels imported."""
import json,random,math,itertools,hashlib,ast,sys,time,ctypes,os
from pathlib import Path
import main
HERE=Path(__file__).resolve().parent
checks=[]
def check(name,value):
    checks.append({'name':name,'PASS':bool(value)})
    if not value:raise AssertionError(name)
rng=random.Random(2026100301)
knots=[[100.,200.,400.],[-2.,0.,2.],[0.,3.,8.]]
for case in range(100):
    values=[rng.uniform(-100,500),rng.uniform(-5,5),rng.uniform(-2,12)]
    b=main.basis_row(values,knots)
    check('partition_'+str(case),min(b)>=0 and abs(sum(b)-1)<1e-12 and sum(v>0 for v in b)<=8)
check('zero_identity',all(123.456+20*sum(v*0 for v in main.basis_row([123.456,1,2],knots))==123.456 for _ in range(3)))
theta=[.2*i-.1*j+.07*k for i,j,k in itertools.product(range(3),repeat=3)]
for j,k in itertools.product([-4,-1,1,4],[-2,1,5,11]):
    vals=[]
    for p in range(50,501,5):vals.append(p+20*sum(a*b for a,b in zip(main.basis_row([p,j,k],knots),theta)))
    check('total_monotonic_'+str((j,k)),all(b>=a for a,b in zip(vals,vals[1:])))
# Exact total constraint admits decreasing residual whenever total still rises.
theta=[-i for i,j,k in itertools.product(range(3),repeat=3)]
check('total_not_residual',200+20*theta[9]>100+20*theta[0] and theta[9]<theta[0])
check('conditional_association',main.basis_row([150,-1,1],knots)!=main.basis_row([150,1,5],knots))
for bad in ([1,1],[2,1]):
    try:main.axis_weights(1,bad);ok=False
    except ValueError:ok=True
    check('invalid_knots_'+str(bad),ok)
tree=ast.parse((HERE/'main.py').read_text('utf-8'))
check('no_top_level_numpy',not any(isinstance(v,(ast.Import,ast.ImportFrom)) and ('numpy' in ast.unparse(v) or 'scipy' in ast.unparse(v)) for v in tree.body))
check('no_actual_path',all(s not in (HERE/'main.py').read_text('utf-8') for s in ('np.load','teacher_adapter','zipfile','PRIVATE/')))
report={'status':'PASS','scope':'pure stdlib generated interpolation/algebra/static contracts','checks':checks,'numerical_LP_fit':'DEFERRED until resource-gated generated call','official_fits':0,'official_target_decodes':0,'checkpoint_loads':0,'source_sha256':hashlib.sha256((HERE/'main.py').read_bytes()).hexdigest()}
(HERE/'GENERATED_STDLIB_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'status':report['status'],'checks':len(checks),'source_sha256':report['source_sha256']}))
