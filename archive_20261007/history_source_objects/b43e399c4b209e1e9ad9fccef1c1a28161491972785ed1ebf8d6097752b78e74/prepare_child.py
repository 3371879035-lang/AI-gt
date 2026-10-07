from pathlib import Path
import hashlib,json
H=Path(__file__).parent;P=H.parent
main=(P/'gmdh_model.py').read_text()
old="""        if candidates[0][0]>=best-1e-10:break
        best=candidates[0][0];state['chosen']=candidates[0][1];pool=[q[1] for q in retained]"""
new="""        layer_best=candidates[0][0]
        if layer_best<best-1e-10:
            best=layer_best;state['chosen']=candidates[0][1]
        # Progress is relative to previous polynomial layer, not the global
        # affine/median serving incumbent. First layer always supplies a pool.
        if layer>1 and layer_best>=previous_polynomial_best-1e-10:break
        previous_polynomial_best=layer_best
        pool=[q[1] for q in retained]"""
assert main.count(old)==1
(H/'gmdh_model.py').write_text(main.replace(old,new))
tests=(P/'test_contracts.py').read_text()
start=tests.index('class Memory(');end=tests.index('started=time.perf_counter()',start)
# Preserve one pre-import gate, but avoid rewriting gate on subsequent test.
tests=tests[:start]+"""class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
mem=Memory();mem.length=ctypes.sizeof(mem);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
gate=dict(available_gib=mem.available/2**30,cores=os.cpu_count(),minimum_gib=5.9,reserve_cores=2,threads=1,status='PASS' if mem.available/2**30>=5.9 and os.cpu_count()>=3 else 'DEFERRED_RESOURCE')
Path(__file__).with_name('RESOURCE_GATE.json').write_text(json.dumps(gate,indent=2))
if gate['status']!='PASS':print(json.dumps(gate));sys.exit(0)
"""+tests[end:]
insert="""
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
"""
tests=tests.replace("report=dict(status='PASS'",insert+"\nreport=dict(status='PASS'")
(H/'test_contracts.py').write_text(tests)
(H/'PARENT_BINDINGS.json').write_text(json.dumps({n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['gmdh_model.py','test_contracts.py','TEST_REPORT.json','SOURCE_BINDINGS.json']},indent=2))
