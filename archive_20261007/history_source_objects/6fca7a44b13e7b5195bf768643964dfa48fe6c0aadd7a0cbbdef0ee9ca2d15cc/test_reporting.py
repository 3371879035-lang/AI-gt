"""Synthetic JSON/provenance receipt only. Does not invoke recovery or learning."""
import ast,hashlib,importlib.util,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('_report_recovery',HERE/'recover.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
available=r.free()
if available<5.9:raise MemoryError('Synthetic preimport RAM5.9')
import numpy as np
rfm=ROOT/'model_dream/open_source_rfm';v2=rfm/'actual_engineering/run_v2.py'
spec=importlib.util.spec_from_file_location('_report_v2',v2);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
fixture=dict(prep=dict(center=np.array([1.,2.]),scale=np.array([3.,4.])),trace=[np.int64(3),dict(x=np.float32(.5))],tuple_value=(np.array([[1,2],[3,4]]),))
expected=dict(prep=dict(center=[1.,2.],scale=[3.,4.]),trace=[3,dict(x=.5)],tuple_value=[[[1,2],[3,4]]])
for safe in (r.safe,v.json_safe):
    assert json.loads(json.dumps(safe(fixture),allow_nan=False))==expected
    try:json.dumps(safe(dict(x=np.array([float('nan')]))),allow_nan=False)
    except ValueError:pass
    else:raise AssertionError('Nonfinite bypass')
    try:safe(object())
    except TypeError:pass
    else:raise AssertionError('Arbitrary object bypass')
assert sha(SOURCE/'main.py')=='fc6292d049147b4b7c4ecbb8e4dcb8658a7aa776d4961b0a739eee3bff7e8c6a'
assert sha(SOURCE/'actual_engineering/run.py')=='8a9e7a63b99679e22cb818753776fd9e58530051e588c9d22ba5a1075bf649e3'
assert sha(rfm/'main.py')=='404e3b63a436b28dc20e285657cdc8d6be1a7aa68948a0a34ca0cec108869591'
assert sha(rfm/'actual_engineering/run.py')=='922bdf77ba9341fb77a8550bbc3038b412e031b99c1f34bbae6965f854c3d825'
old=SOURCE/'actual_engineering';bindings={p.relative_to(SOURCE).as_posix():sha(p) for p in old.rglob('*') if p.is_file()}
bindings.update({p.name:sha(p) for p in (SOURCE/'main.py',SOURCE/'frozen_teacher.py',SOURCE/'PROPOSAL.json')})
failure=dict(status='POST_LEARNING_REPORT_SERIALIZATION_FAILURE',old_files=bindings,root_cause='prep_refit.center/scale ndarray passed directly to json.dumps. Both traces reach REPORT write after fitted model/same-freshcold/CURVES persistence.',scientific_interpretation='Not yet a reviewed science result; not a learner failure. Original evidence immutable. Recovery adds zero fits.',repair_scope='Root-gated load existing own-fit artifact plus curves and existing cold outputs, write NEW reporting directory only. Unpersisted original minimumRAM/peakRSS remain unknown.',recovery_gate=dict(path='reviews/INPUT_DEFORMATION_REPORTING_RECOVERY_ROOT_REVIEW.json',status='ROOT_APPROVED_ZERO_FIT_REPORTING_RECOVERY',fields=['recovery_helper_sha256','failure_bindings_sha256']),new_fits=0,new_epochs=0)
(HERE/'FAILURE_BINDINGS.json').write_text(json.dumps(failure,indent=2)+'\n','utf-8')
report=dict(status='SYNTHETIC_JSON_REPAIR_PASS',contract_groups=4,available_preimport_gib=available,available_after_gib=r.free(),real_models_data_labels_loaded=False,recovery_helper_sha256=sha(HERE/'recover.py'),rfm_v2_helper_sha256=sha(v2),checks=['Nested ndarray/scalar/tuple JSON fidelity','Nonfinite rejected','Arbitrary objects rejected','Original scientific/helper source hashes unchanged'])
(HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
for p in HERE.glob('*.py'):ast.parse(p.read_text('utf-8'))
rfm_manifest=dict(files={p.relative_to(rfm).as_posix():sha(p) for p in rfm.rglob('*') if p.is_file() and p.name!='SOURCE_MANIFEST.json'},real_training_started=False,reporting_v2_only=True)
(rfm/'SOURCE_MANIFEST.json').write_text(json.dumps(rfm_manifest,indent=2)+'\n','utf-8')
(HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(files={p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='SOURCE_MANIFEST.json'},zero_new_fits=True),indent=2)+'\n','utf-8')
print(json.dumps(dict(report=report,failure_bindings_sha256=sha(HERE/'FAILURE_BINDINGS.json'),repair_manifest_sha256=sha(HERE/'SOURCE_MANIFEST.json'),rfm_manifest_sha256=sha(rfm/'SOURCE_MANIFEST.json')),indent=2))
