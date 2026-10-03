"""Root-gated JSON-only wrapper; original frozen resume_cold, zero fits."""
import pathlib,hashlib,json,importlib.util,sys,os,time,traceback
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FROZEN=ROOT/'model_dream/frozen_latent_pool_4625761bb856'
ARMS=('decode_then_pool','pool_then_decode')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def normalize(v):
    if isinstance(v,dict):return {k:normalize(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [normalize(x) for x in v]
    if type(v).__module__.split('.')[0]=='numpy' and getattr(v,'ndim',None)==0 and callable(getattr(v,'item',None)):return normalize(v.item())
    return v
def write_json(path,value):
    path=pathlib.Path(path);tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(normalize(value),indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def gate(arm):
    p=HERE/'ROOT_GATE.json'
    if not p.exists():raise ValueError('Separate recovery root gate absent; no actual recovery')
    g=json.loads(p.read_text(encoding='utf-8-sig'))
    if g['status']!='ROOT_APPROVED_ZERO_FIT_COLD_JSON_RECOVERY' or g['wrapper_sha256']!=sha(__file__) or arm not in g['approved_arms']:raise ValueError('Recovery gate identity')
    for rel,digest in g['frozen_bindings'].items():
        target=(FROZEN/rel).resolve()
        if not target.is_relative_to(FROZEN.resolve()) or sha(target)!=digest:raise ValueError('Frozen evidence drift '+rel)
    required={'source.py','protocol.json','adapter/main.py','adapter/run.py','adapter/resource_guard.py','adapter/cold_attempts.py','adapter/execution_mutex.py','adapter/ROOT_GATE.json'}
    private='adapter/PRIVATE/'+arm+'/'
    required|={private+n for n in ('START.json','FAILURE.json','FIT_COMPLETE.json','selection_PERSISTED.json','refit_PERSISTED.json')}
    for label in ('selected','selection_terminal','refit','refit_terminal'):
        required|={private+label+s for s in ('.pt','_INPUT.npz','_EXPECTED.npy')}
    if not required.issubset(g['frozen_bindings']):raise ValueError('Incomplete source/private recovery gate')
    if g.get('test_sha256')!=sha(HERE/'test_json.py') or g.get('test_report_sha256')!=sha(HERE/'JSON_TEST_REPORT.json'):raise ValueError('Recovery generated-test binding')
    return g
def identity():
    import psutil
    p=psutil.Process()
    return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),argv=list(sys.argv),wrapper_sha256=sha(__file__),frozen_helper_sha256=sha(FROZEN/'adapter/run.py'))
def exclusive(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(normalize(value),f,indent=2,allow_nan=False)
def recover(arm):
    g=gate(arm);directory=HERE/arm;directory.mkdir(exist_ok=True)
    exclusive(directory/'START.json',identity())
    before={rel:sha(FROZEN/rel) for rel in g['frozen_bindings']}
    spec=importlib.util.spec_from_file_location('_unchanged_frozen_recovery_helper',FROZEN/'adapter/run.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    # Original H/ROOT_GATE/source/private identities are deliberately retained.
    saved=[]
    def reporting_write(path,value):
        path=pathlib.Path(path)
        if path.exists():
            backup=directory/('PRESERVED_'+str(time.time_ns())+'_'+path.name)
            with backup.open('xb') as f:f.write(path.read_bytes())
            saved.append(dict(original_path=str(path),preserved_path=str(backup),sha256=sha(backup)))
        write_json(path,value)
    def recovery_failure(path,state,guard,error):
        # Preserve original FAILURE bytes. Recovery has separate error evidence.
        write_json(directory/'RECOVERY_ERROR.json',dict(error=repr(error),traceback=traceback.format_exc(),phase=state['phase'],completed_stages=state['completed_stages'],resources=guard.report(),identity=identity(),new_fit_calls=0))
    original.write=reporting_write;original.record_failure=recovery_failure
    private=FROZEN/'adapter/PRIVATE'/arm
    mutable_names={'COLD_PROGRESS.json','COLD_COMPLETE.json','REPORT.json'}|{label+suffix for label in ('selected','selection_terminal','refit','refit_terminal') for suffix in ('_SAME.npy','_REORDERED.npy')}
    # Original numeric cold path writes these comparison outputs. Preserve any
    # previous bytes before invoking it; do not patch numerical operations.
    for name in sorted(mutable_names):
        p=private/name
        if p.exists():
            backup=directory/('BEFORE_RECOVERY_'+name)
            with backup.open('xb') as f:f.write(p.read_bytes())
            saved.append(dict(original_path=str(p),preserved_path=str(backup),sha256=sha(backup)))
    try:
        original.resume_cold(arm)
        after={rel:sha(FROZEN/rel) for rel in before}
        allowed={str((private/n).relative_to(FROZEN)).replace('\\','/') for n in mutable_names}
        immutable_drift=[rel for rel in before if after[rel]!=before[rel] and rel.replace('\\','/') not in allowed]
        if immutable_drift:raise ValueError('Immutable original bound evidence changed: '+repr(immutable_drift))
        write_json(directory/'RECOVERY_COMPLETE.json',dict(status='ZERO_FIT_ORIGINAL_COLD_RECOVERED_JSON_REPORTING',identity=identity(),new_fit_calls=0,normalization='numpy scalar item only, numeric tolerance/comparison unchanged',preserved_prior_outputs=saved,original_bound_evidence_unchanged=True,original_report_path=str(FROZEN/'adapter/PRIVATE'/arm/'REPORT.json')))
    except BaseException as error:
        if not (directory/'RECOVERY_ERROR.json').exists():write_json(directory/'RECOVERY_ERROR.json',dict(error=repr(error),traceback=traceback.format_exc(),identity=identity(),new_fit_calls=0,preserved_prior_outputs=saved))
        raise
    finally:write_json(directory/'PRESERVED_OUTPUTS.json',saved)
if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--resume-cold' or sys.argv[2] not in ARMS:raise ValueError('Only root-gated --resume-cold arm; no arm/pair/training API')
    recover(sys.argv[2])
