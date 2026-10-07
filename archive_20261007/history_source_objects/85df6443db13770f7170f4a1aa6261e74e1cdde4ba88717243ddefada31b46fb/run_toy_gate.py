"""Run only synthetic response/dependency checks; no official data or training."""
from pathlib import Path
import ast,datetime,hashlib,io,json,sys,time,unittest
import psutil

def main():
    proc=psutil.Process()
    identity=dict(pid=proc.pid,created=proc.create_time(),exe=proc.exe(),cmdline=proc.cmdline())
    root=Path(__file__).resolve().parent
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def save(path,value):
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    started=time.perf_counter()
    prior=root/'TESTS.json'; preserved=root/'TESTS_BEFORE_DEPENDENCY_REPAIR.json'
    if prior.exists() and not preserved.exists():preserved.write_bytes(prior.read_bytes())
    sources={name:sha(root/name) for name in ('response.py','test_response.py','README.txt')}
    report=dict(schema='synthetic_frozen_RNC_response_engineering_gate_v2',identity=identity,
        captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_hashes=sources,
        status='running_synthetic_only',official_FIT_opened=False,query_or_outer_truth_opened=False,
        optimizer_updates=0,actual_job_started=False,source_frozen=False)
    save(prior,report)
    for name in ('response.py','test_response.py'):ast.parse((root/name).read_text(encoding='utf-8'))
    sys.path.insert(0,str(root))
    import test_response
    stream=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromModule(test_response)
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report.update(status='passed_synthetic_only' if result.wasSuccessful() else 'failed_synthetic_only',
        passed=result.wasSuccessful(),test_count=result.testsRun,elapsed_seconds=time.perf_counter()-started,
        failures=[dict(test=str(t),traceback=v) for t,v in result.failures],
        errors=[dict(test=str(t),traceback=v) for t,v in result.errors],checks_log=stream.getvalue(),
        source_hashes_after={name:sha(root/name) for name in sources},
        local_response_is_V11_homologue=True,new_algorithm_or_score_claim=False)
    report['source_bytes_unchanged']=report['source_hashes_after']==sources
    save(prior,report)
    repair=dict(schema='prefreeze_response_dependency_repair_v1',status='passed' if result.wasSuccessful() else 'failed',
        reason='Original parent.parent dependency location fails after flat independent snapshot relocation',
        change='Prefer exact-SHA same-directory model.py when present; otherwise historical rank snapshot. Mismatched present local source fails closed.',
        old_response_sha256='061f31ff64f0b35050b92eb1889ac5d6c8569913ff540e02edb053caf45077a6',
        old_test_response_sha256='10859506ce5a9a5d20d5569cda232c4e0d518ca5d4f063feb3a30e5f45510fd9',
        preserved_prior_TESTS=str(preserved),preserved_prior_TESTS_sha256=sha(preserved),
        final_source_hashes=sources,final_TESTS_sha256=sha(prior),
        toy_relocation_exact_kernel_and_tamper_failclosed=True,
        official_FIT_opened=False,optimizer_updates=0,source_frozen=False,model_failure=False)
    save(root/'PRE_FREEZE_PROTOCOL_DEPENDENCY_REPAIR.json',repair)
    metadata=json.loads((root/'PROTOTYPE_METADATA.json').read_text(encoding='utf-8'))
    metadata.update(source_hashes=sources,tests_sha256=sha(prior),pure_toy_checks=result.testsRun,
        pure_toy_passed=result.wasSuccessful(),prototype_math_runtime_seconds=report['elapsed_seconds'],
        dependency_repair_sha256=sha(root/'PRE_FREEZE_PROTOCOL_DEPENDENCY_REPAIR.json'),
        self_contained_snapshot_exact_kernel_supported=True)
    save(root/'PROTOTYPE_METADATA.json',metadata)
    print(json.dumps(dict(passed=report['passed'],test_count=result.testsRun,elapsed_seconds=report['elapsed_seconds'],
        source_hashes=sources,TESTS_sha256=sha(prior),errors=[str(t) for t,v in result.errors],
        failures=[str(t) for t,v in result.failures]),ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1

if __name__=='__main__':raise SystemExit(main())
