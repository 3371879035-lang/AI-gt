import hashlib, importlib.util, json, pathlib, unittest
P=pathlib.Path(__file__).resolve().parent;OLD=P.parent/'future_readiness_controller'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={p.name:sha(p) for p in OLD.iterdir() if p.is_file()}
suite=unittest.defaultTestLoader.discover(str(P),pattern='test_*.py');r=unittest.TextTestRunner(verbosity=1).run(suite)
# Reproduce the two old bugs using its original injectable fixture.
spec=importlib.util.spec_from_file_location('oldfixture',OLD/'test_generated.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
f=old.Fixture();c,v=f.ready();who=dict(pid=888,create_time=50.,exe=v['fit_argv'][0],cmdline=v['fit_argv']);f.live[888]=who;c.launcher=lambda request:who
replay=c.tick_fit()
f=old.Fixture();c,v=f.persisted();n=[100.]
def advancing():n[0]+=1;return n[0]
c.clock=advancing;c.request_cold('job_a');ticket=f.store.snapshot()['cold_queue'][0]
after={p.name:sha(p) for p in OLD.iterdir() if p.is_file()}
report=dict(status='GENERATED_ONLY_PRODUCTION_NOT_APPROVED',tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),old_reproductions=dict(replay=replay,wait_seconds=ticket['deadline']-ticket['enqueued_at']),old_files_unchanged=before==after,old_bindings=before,real_spawns=0,real_fits=0,target_reads=0,model_loads=0,production_adapters='DEFERRED',independent_review='DEFERRED')
(P/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
assert r.wasSuccessful() and before==after and replay=='LAUNCHED' and report['old_reproductions']['wait_seconds']==61
