"""Root-gated recovery of completed A reporting only. ZERO training calls.
Old source/logs/models/curves are read-only. Outputs live in this new directory.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import ctypes,hashlib,importlib.util,json,pathlib,time
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1];OLD=SOURCE/'actual_engineering'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def safe(value):
    if isinstance(value,dict):return {key:safe(v) for key,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if type(value).__module__.split('.')[0]=='numpy' and hasattr(value,'tolist'):return safe(value.tolist())
    raise TypeError('Unsupported report value '+type(value).__name__)
def write(path,value):
    text=json.dumps(safe(value),indent=2,allow_nan=False)+'\n';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,'utf-8')
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def main():
    initial=free()
    if initial<5.9:raise MemoryError('RAM preimport5.9')
    gate=json.loads((ROOT/'reviews/INPUT_DEFORMATION_REPORTING_RECOVERY_ROOT_REVIEW.json').read_text('utf-8'))
    if gate['status']!='ROOT_APPROVED_ZERO_FIT_REPORTING_RECOVERY' or gate['recovery_helper_sha256']!=sha(pathlib.Path(__file__)) or gate['failure_bindings_sha256']!=sha(HERE/'FAILURE_BINDINGS.json'):raise ValueError('Recovery source gate')
    evidence=json.loads((HERE/'FAILURE_BINDINGS.json').read_text('utf-8'))
    for name,digest in evidence['old_files'].items():
        if sha(SOURCE/name)!=digest:raise ValueError('Old evidence drift '+name)
    if (HERE/'COMPACT.json').exists():raise ValueError('No overwrite prior recovery')
    import numpy as np,torch
    torch.set_num_threads(1);mod=load(SOURCE/'main.py','_same_actual_deformation')
    proposal=json.loads((SOURCE/'PROPOSAL.json').read_text('utf-8'))
    warm_path=ROOT/'data/warm_experts/dev0/manifest.json'
    if sha(warm_path)!=proposal['input_bindings']['data/warm_experts/dev0/manifest.json']:raise ValueError('Original teacher manifest drift')
    warm=json.loads(warm_path.read_text('utf-8'));results={}
    for arm in ('tangent','nonlinear'):
        if free()<5:raise MemoryError('RAM reserve5')
        private=OLD/'PRIVATE'/arm;curves=json.loads((private/'CURVES.json').read_text('utf-8'));selection=curves['selection'];refit=curves['refit']
        best=float('inf');epoch=0
        for row in selection:
            if row['selection_time_mae_min']<best-1e-10:best=row['selection_time_mae_min'];epoch=row['epoch']
        if len(refit)!=epoch+1 or refit[-1]['epoch']!=epoch:raise ValueError('Refit settings/curve mismatch')
        expected=np.load(private/'EXPECTED.npy',allow_pickle=False);fresh=np.load(private/'FRESH.npy',allow_pickle=False)
        if not np.array_equal(expected,fresh):raise ValueError('Existing fresh output mismatch')
        model=mod.Model.load(private/'model.pt')
        identities={};fit_hashes={}
        for stage in ('selection','refit'):
            item=warm[stage];fit=item['fit_idx'];query=item['query_idx'];fit_hash=hashlib.sha256(np.asarray(fit,dtype='<i8').tobytes()).hexdigest();fit_hashes[stage]=fit_hash
            if set(fit)&set(query) or len(item['entries'])!=13:raise ValueError('Warm stage overlap')
            identities[stage]=[]
            for entry in item['entries']:
                for path,digest in (('checkpoint_path','checkpoint_sha256'),('source_path','source_sha256'),('metadata_path','metadata_sha256')):
                    if sha(entry[path])!=entry[digest]:raise ValueError('Warm binding drift')
                metadata=json.loads(pathlib.Path(entry['metadata_path']).read_text('utf-8'))
                if metadata['fit_idx']!=fit or metadata.get('evaluation_labels_used') is not False:raise ValueError('Teacher identity')
                identities[stage].append(dict(fit_hash=fit_hash,fit_rows=len(fit),checkpoint_sha256=entry['checkpoint_sha256'],source_sha256=entry['source_sha256'],metadata_sha256=entry['metadata_sha256']))
        if fit_hashes['selection']==fit_hashes['refit'] or any(s['fit_idx_hash']!=fit_hashes['refit'] for s in model.teacher.states):raise ValueError('Saved ownfit identity')
        with np.load(private/'COLD_INPUT.npz',allow_pickle=False) as packet:
            if set(packet.files)!={'X','parent'}:raise ValueError('Cold packet unexpected labels')
            same=model.predict(packet['X'],packet['parent'])
            if not np.array_equal(same,expected) or not np.array_equal(expected[:,0],packet['parent'][:,0]):raise ValueError('Saved samecold/Iron mismatch')
        write(HERE/'PRIVATE'/arm/'RECOVERED_REPORT.json',dict(recovery_scope='Existing ownfit artifact/curves and existing fresh output; no learner call',teacher_identity=identities,prep_refit=model.prep.__dict__,refit_config=model.c,selected_epoch=epoch,original_failure='ndarray report encoding',original_samecold_and_freshcold_completed_before_exception=True,original_selection_diagnostics_not_serialized=True,resource_min_during_original_fit_not_persisted=True))
        parent=selection[0]['selection_time_mae_min'];results[arm]=dict(status='COMPLETED_LEARNING_REPORTING_RECOVERED',selected_epoch=epoch,parent_inner_mae_min=parent,selected_inner_mae_min=best,inner_improvement_min=parent-best,total_original_actual_epochs=len(selection)-1+epoch,same_cold_exact=True,fresh_cold_exact=True,iron_unchanged=True,outer_scored=False,outer_targets_decoded=False,new_fits=0,original_available_min_gib=None,original_peak_rss_gib=None,benefit_established=False)
        del model
    write(HERE/'COMPACT.json',dict(status='ZERO_FIT_REPORTING_RECOVERY_COMPLETE',results=results,old_incomplete_record_preserved=True,new_fits=0,new_epochs=0,outer_scored=False,available_initial_gib=initial,available_final_gib=free(),benefit_established=False))
    write(HERE/'RECOVERY_OUTPUT_MANIFEST.json',{p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*') if p.is_file() and p.name!='RECOVERY_OUTPUT_MANIFEST.json'})
if __name__=='__main__':main()
