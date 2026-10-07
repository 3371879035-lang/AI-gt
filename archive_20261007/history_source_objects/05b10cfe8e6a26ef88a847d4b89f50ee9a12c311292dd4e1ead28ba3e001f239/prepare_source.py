"""Stdlib-only preparation. Never imports or runs scientific code."""
import ast, hashlib, json, pathlib
HERE=pathlib.Path(__file__).resolve().parent
SOURCE=HERE.parent
ROOT=SOURCE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
old=SOURCE/'actual_engineering/run.py'
s=old.read_text('utf-8')
s=s.replace('Source-only paired dev0 engineering; no execution without root hash gate.','Unstarted transitions only; separately frozen root gate required; no pair completion claim.')
s=s.replace("ARMS=('diagonal','transitions');GATE=ROOT/'reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json'", "ARMS=('transitions',);GATE=ROOT/'reviews/FUNCTION_TRAIN_UNSTARTED_TRANSITIONS_ROOT_GATE.json'")
start=s.index('def bind(');end=s.index('\ndef numeric(',start)
s=s[:start]+'''def bind(preimport=True):
    stopped();g=json.loads(GATE.read_text('utf-8'));plan=json.loads((SOURCE/'PROPOSAL.json').read_text('utf-8'))
    if g.get('status')!='ROOT_APPROVED_ONE_UNSTARTED_TRANSITIONS_SELECTION_OWNREFIT' or g.get('actual_fits_authorized')!=2 or g.get('root_read_entire_helper_and_protocol') is not True:raise ValueError('New root approval required')
    for key,name in [('helper_sha256','run.py'),('protocol_sha256','PROTOCOL.json'),('manifest_sha256','SOURCE_MANIFEST.json'),('AST_report_sha256','AST_REPORT.json')]:
        if g.get(key)!=sha(HERE/name):raise ValueError('Exact independent frozen gate '+name)
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text('utf-8'))
    for rel,h in manifest['bound_sha256'].items():
        target=ROOT/rel
        if not target.resolve().is_relative_to(ROOT.resolve()) or sha(target)!=h:raise ValueError('Source/input/evidence drift '+rel)
    oldarm=SOURCE/'actual_engineering/PRIVATE/transitions'
    if oldarm.exists():raise ValueError('Original transitions directory state changed; no restart')
    initial=ram()
    if preimport and initial<5.9:raise MemoryError('Preimport5.9GiB')
    return g,plan,initial
''' +s[end:]
s=s.replace("def arm_run(arm,cold=None):\n    gate,plan,initial=bind();import psutil", "def arm_run(arm,cold=None):\n    if arm!='transitions':raise ValueError('Unstarted transitions only')\n    gate,plan,initial=bind();import psutil")
s=s.replace("    idle=psutil.cpu_count(logical=True)*(1-psutil.cpu_percent(interval=.5)/100)", "    cores=psutil.cpu_count(logical=True)\n    if cores!=22:raise RuntimeError('Fixed22logical admission')\n    idle=cores*(1-psutil.cpu_percent(interval=.5)/100)")
s=s.replace("    import numpy as np,torch\n    torch.set_num_threads(1);m=load(SOURCE/'main.py','_owned_function_train');p=HERE/'PRIVATE'/arm;p.mkdir(parents=True,exist_ok=True)","    m=load(SOURCE/'main.py','_owned_function_train')\n    import numpy as np,torch\n    torch.set_num_threads(1);p=HERE/'PRIVATE'/arm;p.mkdir(parents=True,exist_ok=True)")
needle="        write(p/(phase+'_CURVES.json'),dict(curves=out['curves'],origin_curve=out['origin_curve'],selected_settings=out['selected_settings'],diagnostics=out['diagnostics']));return out"
replacement="""        write(p/(phase+'_CURVES.json'),dict(curves=out['curves'],origin_curve=out['origin_curve'],selected_settings=out['selected_settings'],diagnostics=out['diagnostics']))
        # Save each returned model immediately, before another fit or any cold child.
        stage_models=[('selected',out['model']),('learned',out['learned_model'])] if phase=='selection' else [('refit',out['model'])]
        for tag,model in stage_models:
            model.save(p/(tag+'_model.pt'))
            expected=model.predict(args[4],args[5])
            np.savez(p/(tag+'_COLD_INPUT.npz'),X=args[4],parent=args[5])
            np.save(p/(tag+'_EXPECTED.npy'),expected,allow_pickle=False)
            write(p/(tag+'_FIT_EVIDENCE.json'),dict(phase=phase,fit_rows=len(args[1]),fit_idx=(a if phase=='selection' else tr).tolist(),query_idx=(b if phase=='selection' else va).tolist(),prep=model.prep.state(),center=model.center,scale=model.scale,model_sha256=sha(p/(tag+'_model.pt')),expected_sha256=sha(p/(tag+'_EXPECTED.npy')),cold_input_sha256=sha(p/(tag+'_COLD_INPUT.npz')),outer_targets_decoded=False))
        write(p/'PARTIAL_FIT_STATUS.json',dict(status='PARTIAL_PRESERVED_NO_RETRY',calls=calls,completed_phases=phases,outer_scored=False,paired_complete=False))
        return out"""
assert needle in s;s=s.replace(needle,replacement)
needle="        if ram()<5.9:raise MemoryError('Fresh preimport5.9')"
s=s.replace(needle,"    write(p/'ALL_MODELS_PERSISTED.json',dict(tags=['selected','refit','learned'],actual_fits=calls,outer_targets_decoded=False))\n    for tag in ('selected','refit','learned'):\n        expected=np.load(p/(tag+'_EXPECTED.npy'),allow_pickle=False)\n        if ram()<5.9:raise MemoryError('Fresh preimport5.9')")
s=s.replace("status='PAIRED_ARM_COMPLETE_LOCAL_ONLY'","status='UNSTARTED_TRANSITIONS_COMPLETE_LOCAL_ONLY',paired_complete=False,diagonal_refit_and_terminal_unavailable=True,benefit_established=False,candidate=False")
start=s.index('\ndef launch():');s=s[:start]+'''
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actual',action='store_true');parser.add_argument('--arm',choices=ARMS,default='transitions');parser.add_argument('--cold',choices=['selected','refit','learned']);args=parser.parse_args()
    if not args.actual:raise SystemExit('SOURCE ONLY: --actual and independent exact root gate required')
    try:arm_run(args.arm,args.cold)
    except Exception as e:
        write(HERE/'PRIVATE/transitions/ERROR.json',dict(status='FAIL_CLOSED_PARTIAL_PRESERVED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),outer_scored=False,paired_complete=False));raise
'''
s=s.replace("'--arm',arm,'--cold',tag", "'--actual','--arm',arm,'--cold',tag")
s=s.replace("out=m.fit_predict(*args,**kw);reserve()", "out=m.fit_predict(*args,**kw)")
s=s.replace("        for tag,model in stage_models:\n            model.save(p/(tag+'_model.pt'))", "        for tag,model in stage_models:model.save(p/(tag+'_model.pt'))\n        for tag,model in stage_models:")
s=s.replace("        return out\n    selected,final", "        reserve();return out\n    selected,final")
s=s.replace("        model.save(p/(tag+'_model.pt'));expected=", "        expected=")
s=s.replace("        np.savez(p/(tag+'_COLD_INPUT.npz'),X=x[qr],parent=parent);np.save(p/(tag+'_EXPECTED.npy'),expected);reserve()", "        reserve()")
(HERE/'run.py').write_text(s,encoding='utf-8')
tree=ast.parse(s);dump=ast.dump(tree,include_attributes=False)
assert "m=load(SOURCE/'main.py','_owned_function_train')\n    import numpy as np,torch" in s
assert s.index("write(p/'ALL_MODELS_PERSISTED.json'")<s.index('cp=subprocess.run')
assert 'def launch' not in s and "ARMS=('transitions',)" in s
assert 'p.unlink' not in s and 'kill(' not in s and 'terminate(' not in s
write(HERE/'AST_REPORT.json',dict(status='STDLIB_SOURCE_AST_CHECK_PASS_NO_NUMERIC_IMPORT',helper_sha256=sha(HERE/'run.py'),helper_AST_sha256=hashlib.sha256(dump.encode()).hexdigest(),scope='exactly transitions; no launcher/pair completion',main_loaded_before_cached_numeric_imports=True,all_models_persist_before_cold=True,no_process_mutation=True,actual_execution=False))
plan=json.loads((SOURCE/'PROPOSAL.json').read_text('utf-8'))
oldgate=json.loads((ROOT/'reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json').read_text('utf-8'))
for rel,h in plan['input_bindings'].items():assert sha(ROOT/rel)==h,rel
for name,h in oldgate['source_files'].items():assert sha(SOURCE/name)==h,name
paths=list(plan['input_bindings'])+[str((SOURCE/n).relative_to(ROOT)).replace('\\','/') for n in oldgate['source_files']]+[str(old.relative_to(ROOT)).replace('\\','/'),'reviews/FUNCTION_TRAIN_ACTUAL_FAILURE_DIAGNOSIS.json','reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_GATE.json',str((SOURCE/'PROPOSAL.json').relative_to(ROOT)).replace('\\','/'),str((SOURCE/'cold_evidence_recovery/REPORT.json').relative_to(ROOT)).replace('\\','/')]
paths.append(str((HERE/'UNSTARTED_PROCESS_EVIDENCE.json').relative_to(ROOT)).replace('\\','/'))
write(HERE/'SOURCE_MANIFEST.json',dict(bound_sha256={p:sha(ROOT/p) for p in sorted(set(paths))},original_transitions_directory_absent=not (SOURCE/'actual_engineering/PRIVATE/transitions').exists()))
write(HERE/'PROTOCOL.json',dict(status='SOURCE_ONLY_NEW_ROOT_GATE_REQUIRED',scope='remaining original transitions selection→ownrefit only',actual_fits_authorized_now=0,fits_pending_separate_root_approval=2,maximum_optimizer_epochs=800,origin_solves=50,origin_IRLS_solves=48,origin_ridge_initializations=2,seed=2026100301,max_epochs=400,patience=80,seconds_per_fit_max=1800,preimport_gib=5.9,runtime_gib=5,native_threads=1,logical_cores=22,observed_total_busy_cap=20,reserved_cores=2,perstart_idle_min=3,load_order='unchanged main 5.9GiB admission before numpy/torch; helper then references cached modules',persistence='selected and terminal saved on selection return; refit saved on refit return; all before cold; failures retain partial',labels='teacher_adapter selective tr only; outer y remains NaN; cold NPZ exact X,parent only; no outer score',pair='incomplete because prior diagonal refit/terminal unrecoverable; no negative scientific feedback or candidate',root_gate=str(GATE) if False else 'reviews/FUNCTION_TRAIN_UNSTARTED_TRANSITIONS_ROOT_GATE.json',required_root_fields=['status','actual_fits_authorized','root_read_entire_helper_and_protocol','helper_sha256','protocol_sha256','manifest_sha256','AST_report_sha256']))
print(json.dumps(dict(helper_sha256=sha(HERE/'run.py'),protocol_sha256=sha(HERE/'PROTOCOL.json'),manifest_sha256=sha(HERE/'SOURCE_MANIFEST.json'),AST_report_sha256=sha(HERE/'AST_REPORT.json')),indent=2))
