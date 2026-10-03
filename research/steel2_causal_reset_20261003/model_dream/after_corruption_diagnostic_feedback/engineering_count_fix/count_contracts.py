"""Necessary mechanical count/receipt contracts. No official data or NN fit."""
import os,sys,pathlib,ast,hashlib,json,ctypes,time,importlib.util,copy
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def function(tree,name):return next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
def main():
    old=HERE/'previous_snapshot';oldtree=ast.parse((old/'main.py').read_text('utf-8'));newtree=ast.parse((SOURCE/'main.py').read_text('utf-8'));checks={}
    for name in ['additive_origin','Prep','Net','Model','validate','guard']:
        checks[name+'_AST_unchanged']=ast.dump(function(oldtree,name),include_attributes=False)==ast.dump(function(newtree,name),include_attributes=False)
    # Only the diagnostic dictionary values/fields differ in fit_predict.
    a=ast.dump(function(oldtree,'fit_predict'),include_attributes=False);b=ast.dump(function(newtree,'fit_predict'),include_attributes=False)
    ao=function(oldtree,'fit_predict');bn=function(newtree,'fit_predict')
    def strip_diagnostics(node):
        class Strip(ast.NodeTransformer):
            def visit_Assign(self,n):
                if any(isinstance(t,ast.Name) and t.id=='diagnostics' for t in n.targets):n.value=ast.Constant('MECHANICAL_DIAGNOSTICS')
                return self.generic_visit(n)
        return Strip().visit(copy.deepcopy(node))
    checks['scientific_fit_predict_AST_unchanged_except_diagnostics']=ast.dump(strip_diagnostics(ao),include_attributes=False)==ast.dump(strip_diagnostics(bn),include_attributes=False)
    diag=function(newtree,'fit_predict')
    assignments=[n for n in ast.walk(newtree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='diagnostics' for t in n.targets)]
    d=assignments[-1].value;counts={k.arg:k.value.value for k in d.keywords if k.arg in ('actual_origin_solves','actual_origin_IRLS_solves','actual_origin_ridge_initializations')}
    checks['source_counts_25_24_1']=counts==dict(actual_origin_solves=25,actual_origin_IRLS_solves=24,actual_origin_ridge_initializations=1)
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    mem=S();mem.length=ctypes.sizeof(mem);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem));available=mem.avail/2**30
    if available<5.9:raise MemoryError('Preimport5.9')
    import psutil
    idle=psutil.cpu_count(logical=True)*(1-psutil.cpu_percent(interval=.5)/100)
    if idle<3:raise RuntimeError('Idle>=3')
    import numpy as np
    from threadpoolctl import threadpool_limits
    solve=np.linalg.solve;calls=[]
    def counted(*args,**kw):calls.append(1);return solve(*args,**kw)
    # Extract and execute only the proven unchanged initializer; no model import.
    scope={'np':np,'guard':lambda callback=None:None};code=ast.Module(body=[function(ast.parse((SOURCE/'main.py').read_text('utf-8')),'additive_origin')],type_ignores=[]);exec(compile(code,'owned_initializer_count','exec'),scope)
    rng=np.random.default_rng(837);q=rng.normal(size=(16,2,3));y=rng.normal(size=16)
    try:
        np.linalg.solve=counted
        with threadpool_limits(limits=1):beta,curve=scope['additive_origin'](q,y)
    finally:np.linalg.solve=solve
    checks['instrumented25linear_solves']=len(calls)==25;checks['24IRLSrows']=len(curve)==24;checks['finite_initializer']=bool(np.isfinite(beta).all());checks['fourfits_total100']=len(calls)*4==100;checks['fourfits_IRLS96_ridge4']=len(curve)*4==96 and (len(calls)-len(curve))*4==4
    helper=(SOURCE/'actual_engineering/run.py').read_text('utf-8');ast.parse(helper)
    for token in ['actual_origin_solves\']!=25','maximum_origin_solves=100','maximum_origin_IRLS_solves=96','maximum_origin_ridge_initializations=4','create_time=psutil.Process().create_time()','executable=sys.executable','command=psutil.Process().cmdline()','sys_argv=list(sys.argv)','helper_sha256=sha(__file__)','source_sha256=sha(SOURCE/\'main.py\')','write(HERE/(arm+\'_PROCESS.json\')','idle<3','initial>=7.5 and idle>=4','initial<5.9','now<5','core_cap=20','native_threads=1','stopped()']:
        checks['helper_'+token]=token in helper
    checks['prior_snapshot_hashes_valid']=all(sha(old/n)==h for n,h in json.loads((old/'PRESERVED_BINDINGS.json').read_text('utf-8')).items())
    if not all(checks.values()):raise AssertionError([k for k,v in checks.items() if not v])
    report=dict(status='MECHANICAL_COUNT_RECEIPT_CONTRACT_PASS',checks=checks,check_count=len(checks),linear_solves_in_this_test=len(calls),IRLS_rows=len(curve),real_data_read=False,model_import=False,model_fit=False,unchanged_science_suite_rerun=False,main_sha256=sha(SOURCE/'main.py'),helper_sha256=sha(SOURCE/'actual_engineering/run.py'),preimport_available_gib=available,initial_idle_cores=idle,native_threads=1)
    (HERE/'COUNT_CONTRACT_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps({k:report[k] for k in ('status','check_count','linear_solves_in_this_test','model_fit')}))
if __name__=='__main__':main()
