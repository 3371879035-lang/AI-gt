import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,tempfile,subprocess,sys,ctypes,time
from pathlib import Path
class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
mem=Memory();mem.length=ctypes.sizeof(mem);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
gate=dict(available_gib=mem.available/2**30,cores=os.cpu_count(),minimum_gib=5.9,reserve_cores=2,threads=1,status='PASS' if mem.available/2**30>=5.9 and os.cpu_count()>=3 else 'DEFERRED_RESOURCE')
Path(__file__).with_name('RESOURCE_GATE.json').write_text(json.dumps(gate,indent=2))
if gate['status']!='PASS':print(json.dumps(gate));sys.exit(0)
started=time.perf_counter()
import numpy as np
from gmdh_model import construct,split,fit_predict,Model,design,solve
HERE=Path(__file__).parent
tests=[]
def check(name,fn):fn();tests.append(dict(name=name,status='PASS'))
def require_error(fn):
    try:fn()
    except (ValueError,FloatingPointError):return
    raise AssertionError('Expected failclosed error')
rng=np.random.default_rng(1729);x=rng.uniform(-1,1,(500,4));names=['a','b','c','spout_no'];x[:,3]=rng.integers(0,3,len(x));t=30+7*(x[:,0]*x[:,1])**2+2*x[:,2];y=np.column_stack([np.full(len(x),100.),t]);parent=np.column_stack([np.full(len(x),100.),np.full(len(x),30.)])
flat=construct(x,t,names,'flat');deep=construct(x,t,names,'composed');bi,ri=split(x)
def recursive():
    assert deep.state['chosen'].startswith(('L2','L3','L4'))
    assert deep.state['diagnostics']['chosen_regular_mae']<flat.state['diagnostics']['chosen_regular_mae']*.8
    assert any(n['parents'][0].startswith('L') for n in deep.state['nodes'])
check('nonzero_recursive_composed_polynomial',recursive)
def first_layer():
    assert flat.state['diagnostics']['layers'][0]==deep.state['diagnostics']['layers'][0]
check('flat_composed_exact_first_layer',first_layer)
def reg_separation():
    changed=t.copy();changed[ri]=changed[ri]+10*x[ri,2]
    m=construct(x,changed,names,'composed')
    a=deep.state['diagnostics']['layers'][0]['candidate_bindings'];b=m.state['diagnostics']['layers'][0]['candidate_bindings']
    assert [(q['id'],q['coef'],q['stats']) for q in a]==[(q['id'],q['coef'],q['stats']) for q in b]
    assert deep.state['diagnostics']['layers'][0]['retained']!=m.state['diagnostics']['layers'][0]['retained'] or deep.state['chosen']!=m.state['chosen']
check('regularity_changes_topology_not_same_unit_coefficients',reg_separation)
def query_independence():
    a=fit_predict({},x,y,parent,x[:12],parent[:12],names,0,selection_y=y[:12]);b=fit_predict({},x,y,parent,x[:12],parent[:12],names,999,selection_y=y[:12]*2)
    assert a['model'].state==b['model'].state;assert np.array_equal(a['prediction'],b['prediction'])
    ref=fit_predict({},x,y,parent,x[:12],parent[:12],names,1,selected_settings=a['selected_settings']);assert ref['model'].state==a['model'].state
check('worker_query_labels_seed_and_refit_algorithm_invariance',query_independence)
def nominal():
    assert all(q['kind']=='nominal' for q in deep.state['features'] if q['index']==3)
    unseen=x[:5].copy();unseen[:,3]=999;assert np.isfinite(deep.predict(unseen)).all()
    z=x.copy();z[ri,3]=999;m=construct(z,t,names,'flat')
    # Split identities change when X changes, so build vocabulary test uses
    # actual resulting build partition rather than assuming old assignments.
    bb,_=split(z);assert {q['value'] for q in m.state['features'] if q['index']==3}==set(z[bb,3])
check('build_nominal_vocabulary_no_ordinal_sequence',nominal)
def permutation():
    p=rng.permutation(len(x));m=construct(x[p],t[p],names,'composed')
    assert m.state==deep.state
    xx=np.vstack([x,x[:8]]);bb,rr=split(xx)
    assert not {xx[i].tobytes() for i in bb}&{xx[i].tobytes() for i in rr}
check('row_order_invariance_duplicate_group_isolation',permutation)
def objective():
    a=np.column_stack([np.ones(20),np.arange(20)/20]);b=np.arange(20.)
    c=solve(a,b);grad=a.T@(a@c-b)/len(a)+np.array([0,1e-6*c[1]])
    assert np.max(np.abs(grad))<1e-12
    d,s=design(x[:20,0],x[:20,1]);assert np.allclose(np.mean(d*d,axis=0),1.)
check('declared_mean_square_ridge_and_build_design_rms',objective)
def invalid():
    require_error(lambda:construct(x,np.full(len(x),-1.),names,'flat'))
    require_error(lambda:construct(x[:5],t[:5],names,'flat'))
    require_error(lambda:deep.predict(np.full((2,4),np.nan)))
    require_error(lambda:deep.predict(x[:2,:3]))
    require_error(lambda:deep.predict(x[:2],np.ones((3,2))))
    s=json.loads(json.dumps(deep.state));s['chosen']='median';s['median']=-1e9;require_error(lambda:Model(s).predict(x[:2]))
    s=json.loads(json.dumps(deep.state));s['chosen']='median';s['median']=10;s['target_scale']=1e308;require_error(lambda:Model(s).predict(x[:2]))
check('shape_nonfinite_positive_failclosed',invalid)
def cold():
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        p=Path(td)/'state.json';deep.save(p);m=Model.load(p);assert np.array_equal(m.predict(x),deep.predict(x))
        xp=Path(td)/'query.json';xp.write_text(json.dumps(x[:8].tolist()));op=Path(td)/'pred.json'
        code='import json,sys;from gmdh_model import Model;from pathlib import Path;m=Model.load(sys.argv[1]);x=json.loads(Path(sys.argv[2]).read_text());Path(sys.argv[3]).write_text(json.dumps(m.predict(x).tolist()))'
        subprocess.run([sys.executable,'-B','-c',code,str(p),str(xp),str(op)],cwd=HERE,check=True)
        assert np.array_equal(np.array(json.loads(op.read_text())),deep.predict(x[:8]))
check('json_save_load_independent_cold_parity',cold)

def recursion_boundary():
    import importlib.util
    spec=importlib.util.spec_from_file_location('v1_readonly',HERE.parent/'gmdh_model.py');v1=importlib.util.module_from_spec(spec);spec.loader.exec_module(v1)
    z=np.random.default_rng(99).uniform(-1,1,(600,4));tt=30+z@np.array([3.,4.,5.,6.]);nn=['a','b','c','d']
    old=v1.construct(z,tt,nn,'composed');new=construct(z,tt,nn,'composed');control=construct(z,tt,nn,'flat')
    assert old.state['chosen']==new.state['chosen']=='affine'
    assert len(old.state['diagnostics']['layers'])==1
    assert len(new.state['diagnostics']['layers'])>=2
    assert new.state['diagnostics']['layers'][0]==control.state['diagnostics']['layers'][0]
    assert new.state['diagnostics']['chosen_regular_mae']<new.state['diagnostics']['layers'][0]['best_regular_mae']
    tests.append(dict(name='boundary_observation',status='PASS',v1_layers=len(old.state['diagnostics']['layers']),child_layers=len(new.state['diagnostics']['layers']),chosen=new.state['chosen'],affine_mae=new.state['diagnostics']['chosen_regular_mae'],first_polynomial_mae=new.state['diagnostics']['layers'][0]['best_regular_mae']))
check('global_affine_does_not_block_polynomial_progress',recursion_boundary)


def raw_reentry():
    z=np.random.default_rng(7).uniform(-1,1,(700,26));tt=40+z.sum(1);nn=[f'f{i}' for i in range(26)]
    m=construct(z,tt,nn,'composed');first=m.state['diagnostics']['layers'][0]
    first_kept={q['id']:q for q in first['candidate_bindings'] if q['id'] in first['retained']}
    ancestry={p for q in first_kept.values() for p in q['parents']}
    missing={f'x{i}' for i in range(26)}-ancestry
    assert missing and len(m.state['diagnostics']['layers'])>=2
    later=[n for n in m.state['nodes'] if not n['id'].startswith('L1_') and any(p in missing for p in n['parents'])]
    assert later, 'No retained later node restored initially omitted raw access'
    assert any(np.linalg.norm(q['coef'][1:])>1e-5 for q in later)
    counts=[q['candidates'] for q in m.state['diagnostics']['layers']]
    assert counts[0]==325 and counts[1]==561
    tests.append(dict(name='raw_reentry_observation',status='PASS',missing_raw_ids=sorted(missing),later_retained_restored=[q['id'] for q in later],candidate_counts=counts,chosen=m.state['chosen']))
check('later_retained_nodes_restore_omitted_raw_access',raw_reentry)

report=dict(status='PASS',seconds=time.perf_counter()-started,tests=tests,prior_error='First test attempted overflow using large scale alone; chosen normalized response happened below1 so no overflow. Contract corrected to deterministic median10*1e308. Production code unchanged.',recursive_chosen=deep.state['chosen'],flat_regular_mae=flat.state['diagnostics']['chosen_regular_mae'],composed_regular_mae=deep.state['diagnostics']['chosen_regular_mae'],sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'gmdh_model.py',Path(__file__)]},numpy_version=np.__version__,scope='Synthetic only; thread1; no real data/model/worker')
(HERE/'TEST_REPORT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
