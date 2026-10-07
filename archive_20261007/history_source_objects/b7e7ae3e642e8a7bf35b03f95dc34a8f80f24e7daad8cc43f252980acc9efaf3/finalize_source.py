"""Stdlib-only final bindings and static helper review; no fit/importrealdata."""
import ast,hashlib,json,pathlib
H=pathlib.Path(__file__).resolve().parent;R=H.parents[1];O=H.parent/'after_symbolic_topology_feedback'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
p=json.loads((H/'PROPOSAL.json').read_text('utf-8'))
rel='model_dream/after_symbolic_topology_feedback/actual_engineering/PRIVATE/learned_edges/CURVES.json'
p['input_bindings'][rel]=sha(R/rel);p['input_bindings']['model_dream/after_symbolic_topology_feedback/main.py']=sha(O/'main.py')
p['prior_common_prefix_curves']=rel
write(H/'PROPOSAL.json',p)
q=H/'actual_engineering/run.py';s=q.read_text('utf-8')
needle="    epochs=selected['selected_settings']['epochs']"
s=s.replace(needle,"    old_curves=json.loads((ROOT/plan['prior_common_prefix_curves']).read_text('utf-8'))['selection']\n    for now,old in zip(selected['curves'][:122],old_curves):\n        if now['epoch']!=old['epoch'] or abs(now['fit_time_mae_min']-old['fit_time_mae_min'])>1e-10 or abs(now['selection_time_mae_min']-old['selection_time_mae_min'])>1e-10:raise ValueError('Original learned warm-prefix mismatch')\n"+needle)
s=s.replace("learned_persistence_scope='Actual terminal deep checkpoint; separate from selected origin'","learned_persistence_scope='Actual terminal deep checkpoint; separate from selected origin',old_warm_prefix_verified=True")
ast.parse(s);q.write_text(s,'utf-8')
receipt=json.loads((O/'PRIMARY_SOURCE_RECEIPT.json').read_text('utf-8'));receipt['mechanism']='Author update_grid_from_samples empirical/uniform grid and curve2coef relocation; our fixed endpoints/257 anchors differ';receipt['frozen_author_source_path']=str(O/'PRIVATE_HISTORY/AUTHOR_SOURCE.json');receipt['frozen_author_source_sha256']=sha(O/'PRIVATE_HISTORY/AUTHOR_SOURCE.json')
write(H/'PRIMARY_SOURCE_RECEIPT.json',receipt)
static={}
for file in H.rglob('*.py'):
    ast.parse(file.read_text('utf-8'));static[str(file.relative_to(H))]=dict(AST_valid=True,sha256=sha(file))
report=json.loads((H/'SYNTHETIC_REPORT.json').read_text('utf-8'))
assert report['source_sha256']==sha(H/'main.py')
write(H/'SOURCE_REVIEW.json',dict(status='SOURCE_AND_SYNTHETIC_ONLY',static=static,actual_helper_executed=False,actual_fits=0,synthetic_groups=len(report['groups']),selection_stationarity_scope='Pure contract only; numerical tests exercised own-refit synthetic path, not a real selection stopping event',private_history_public=False,old_source_changed=False))
files={str(v.relative_to(H)).replace('\\','/'):sha(v) for v in H.rglob('*') if v.is_file() and v.name!='MANIFEST.json'}
write(H/'MANIFEST.json',dict(status='SOURCE_ONLY_ROOT_GATE_REQUIRED',files=files,main_sha256=sha(H/'main.py'),engineering_helper_sha256=sha(q),proposal_sha256=sha(H/'PROPOSAL.json'),synthetic_report_sha256=sha(H/'SYNTHETIC_REPORT.json')))
print(json.dumps({k:v for k,v in json.loads((H/'MANIFEST.json').read_text('utf-8')).items() if k!='files'},indent=2))
