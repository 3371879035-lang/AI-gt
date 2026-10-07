"""Source adaptation of reviewed v3/crossmoment persistence and cold guards."""
import ast,hashlib,json,pathlib
H=pathlib.Path(__file__).resolve().parent;V=H.parent/'latent_pool_runtime_fix_v3/adapter';C=H.parent/'frozen_cross_moment_fccea6af28bc/adapter';D=H/'actual_engineering';D.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bindings=[]
for name in ('resource_guard.py','cold_attempts.py','execution_mutex.py'):
    (D/name).write_bytes((V/name).read_bytes());bindings.append(dict(source=str(V/name),source_sha256=sha(V/name),destination='actual_engineering/'+name,destination_sha256=sha(D/name),exact_copy=True))
old=D/'run.py'
if old.exists():(H/'PRIVATE_HISTORY/preliminary_helper_not_frozen.py').write_bytes(old.read_bytes())
s=(C/'run.py').read_text('utf-8');bindings.append(dict(source=str(C/'run.py'),source_sha256=sha(C/'run.py'),destination='actual_engineering/run.py',exact_copy=False))
s=s.replace("P/'source.py'","P/'main.py'").replace("H/'main.py'","P/'main.py'").replace("'masked_cross_moment'","'nominal'").replace("'active_cross_moment'","'interval'")
start=s.index('def fixed_probe_diagnostics(');end=s.index('def persist_stage(',start)
probe="""def fixed_probe_diagnostics(module,model,fit_x,fit_parent):
    np=module.np;n=min(32,len(fit_x));p=fit_parent[:n];x=fit_x[:n]
    if model.net is None:raw=p[:,1].copy();slope=np.ones(n)
    else:raw,slope=model.values(x,p)
    eps=.01*p[:,1]
    return dict(fit_probe_rows=n,fixed_parameters=True,fixed_normalizer=True,relative_parent_interval=.01,parent_slope_abs_mean=float(np.abs(slope).mean()),parent_slope_min=float(slope.min()),parent_slope_max=float(slope.max()),nominal_floor_count=int((raw<1e-6).sum()),endpoint_floor_count=int((raw-eps*slope<1e-6).sum()+(raw+eps*slope<1e-6).sum()),no_additional_fit=True,no_query_labels=True,no_checkpoint_reselection=True,scope='Fit-X/fixed-ownfit-parent sensitivity only; no accuracy or teacherworld root-cause certificate')

"""
s=s[:start]+probe+s[end:]
s=s.replace("    if fit_x is not None:\n        write(directory/(stage+'_FIXED_PROBE.json'),{name:fixed_probe_diagnostics(module,model,fit_x) for name,model in zip(names,(result['model'],result['terminal_model']))})\n",'')
s=s.replace('fixed_probe_diagnostics(self.module,model,args[1])','fixed_probe_diagnostics(self.module,model,args[1],args[3])')
start=s.index('    required={',s.index('def gate():'));end=s.index('    needed={',start)
s=s[:start]+"    required={'main.py','PROPOSAL.json','MODEL_DECISION.md','GENERATED_TEST_REPORT.json','SYNTHETIC_REPORT.json','actual_engineering/run.py','actual_engineering/resource_guard.py','actual_engineering/cold_attempts.py','actual_engineering/execution_mutex.py','actual_engineering/ANCESTRY_BINDINGS.json','actual_engineering/GENERATED_REPLAY_REPORT.json'}\n"+s[end:]
s=s.replace('count>360 or steps>11520','count>256 or steps>2560').replace("sum(v['actual_passes'] for v in reports)>720 or sum(v['optimizer_updates'] for v in reports)>23040","sum(v['actual_passes'] for v in reports)>512 or sum(v['optimizer_updates'] for v in reports)>5120")
s=s.replace('x,y,parents,names,indices,2026100307','x,y,parents,names,indices,2026100301')
s=s.replace("if result['model'].prep.fingerprint()!=module.Prep(x[fit],names).fingerprint() or result['diagnostics']['memory_rows']!=len(fit):raise ValueError('Own-fit reconstruction')","if result['model'].prep.state()!=module.Prep(x[fit],names).state() or result['diagnostics']['fit_rows']!=len(fit):raise ValueError('Own-fit reconstruction')")
s=s.replace('32*np.finfo(np.float32).eps','32*np.finfo(np.float64).eps').replace('Unchanged32float32eps','Declared32float64eps')
s=s.replace('Root-gated cross-moment pilot helper','Root-gated parent-channel interval pilot helper')
s=s.replace('        selected,final=worker.learning_calls',"        if len(a)!=1100 or len(tr)!=1376:raise ValueError('Canonical bounded supports')\n        selected,final=worker.learning_calls")
ast.parse(s);old.write_text(s,'utf-8')
(D/'ANCESTRY_BINDINGS.json').write_text(json.dumps(dict(components=bindings,unchanged_native_resource_identity_mutex_modules=True,run_changes='Graph path/arms/gate source set, samefit probes, fit counts/ownfit fingerprints/seed, stricterfloat64 roworder tolerance; stage persistence, zero-fit cold resume and originalworker/selective decoder retained'),indent=2)+'\n','utf-8')
p=json.loads((H/'PROPOSAL.json').read_text('utf-8'));p['clock']['selection']='At most128epochs; stop after32epochs failing to improve independent best innerTime MAE by1e-10. No fit-slope conjunct.';p['approval_gate']='actual_engineering/ROOT_GATE.json';p['helper_ancestry']='Reviewed runtimev3 resource/cold/mutex bytecopy and frozen crossmoment stage-persist/run adaptation';(H/'PROPOSAL.json').write_text(json.dumps(p,indent=2)+'\n','utf-8')
print(json.dumps(dict(main=sha(H/'main.py'),helper=sha(old)),indent=2))
