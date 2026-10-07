"""Pure generated JSON contracts; no numpy/torch/models/process launches."""
import pathlib,json,importlib.util,hashlib,math,sys,ast
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('_json_only_wrapper',HERE/'recover.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
passed=[]
def check(n,v):
    if not v:raise AssertionError(n)
    passed.append(n)
class FakeScalar:
    __module__='numpy';ndim=0
    def __init__(self,v):self.v=v
    def item(self):return self.v
value=float.fromhex('0x1.5a827a0000000p-12')
out=m.normalize(dict(tolerance=FakeScalar(value),nested=[FakeScalar(3),dict(x=(FakeScalar(value),True))]))
check('scalar_item_exact_numeric_value',out['tolerance'].hex()==value.hex())
check('recursive_dict_list_tuple_conversion',out['nested']==[3,dict(x=[value,True])])
encoded=json.dumps(out,allow_nan=False);decoded=json.loads(encoded)
check('JSON_roundtrip_exact_scalar',decoded['tolerance'].hex()==value.hex())
check('comparison_tolerance_unchanged', (value<=out['tolerance']) and not (value*2<=out['tolerance']))
try:json.dumps(m.normalize(dict(x=FakeScalar(float('nan')))),allow_nan=False);bad=False
except ValueError:bad=True
check('nonfinite_still_rejected',bad)
class ArrayLike:
    __module__='numpy';ndim=1
    def item(self):raise AssertionError('Array must not item-convert')
check('array_not_silently_reinterpreted',isinstance(m.normalize(ArrayLike()),ArrayLike))
testpath=HERE/'GENERATED_JSON.json';m.write_json(testpath,out);check('generated_atomic_writer_roundtrip',json.loads(testpath.read_text())['tolerance']==value)
try:m.gate('pool_then_decode');bad=False
except ValueError:bad=True
check('no_separate_gate_no_actual_recovery',bad)
source=(HERE/'recover.py').read_text();check('only_original_resume_cold_invoked',"original.resume_cold(arm)" in source and 'original.actual_arm(' not in source and 'original.pair(' not in source)
check('original_failure_redirected_preserved',"original.record_failure=recovery_failure" in source and "directory/'RECOVERY_ERROR.json'" in source)
check('prior_progress_report_backed_up_before_write',source.index('with backup.open')<source.index('write_json(path,value)',source.index('def reporting_write')))
check('no_numerical_modules_loaded',not any(k in sys.modules for k in ('numpy','torch','_aggregation_order_graph')))
report=dict(status='PURE_GENERATED_JSON_SCALAR_CONTRACTS_PASSED',count=len(passed),contracts=passed,actual_recoveries=0,model_loads=0,fits=0,official_data_decodes=0,numpy_imports=0,torch_imports=0,wrapper_sha256=hashlib.sha256((HERE/'recover.py').read_bytes()).hexdigest(),test_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
(HERE/'JSON_TEST_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(dict(status=report['status'],count=len(passed),fits=0)))
