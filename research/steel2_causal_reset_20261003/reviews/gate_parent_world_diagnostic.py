"""Approve the inspected evidence-only, selective-TR caller; zero new fits."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1];D=R/'model_dream/parent_world_causal_diagnostic';H=D/'actual_caller'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
g=read(H/'GATE_REQUEST.json')
for rel,h in g['source_files'].items():
    if sha(D/rel)!=h:raise RuntimeError('Diagnostic source drift '+rel)
for rel,h in g['input_bindings'].items():
    if sha(R/rel)!=h:raise RuntimeError('Root-reviewed cache drift '+rel)
t=read(H/'GENERATED_IO_REPORT.json')
if t['count']!=42 or t['new_fits']!=0 or t['official_label_decodes']!=0:raise RuntimeError('Generated IO scope')
g['status']='ROOT_APPROVED_ONE_ZERO_FIT_PARENT_WORLD_DIAGNOSTIC';g['root_source_accepted']=True
g['root_review_time']=datetime.datetime.now(datetime.timezone.utc).isoformat()
g['root_scope']='One descriptive same-row parent-world bridge, literal spout_no predeclared before outputs; decode only legal TR, no fits/checkpoints/correction/selection/outer scores'
g.pop('required_final_root_status',None)
if (H/'ROOT_GATE.json').exists() or (H/'START.json').exists():raise RuntimeError('Existing gate/START; inspect identity, no automatic repeat')
put(H/'ROOT_GATE.json',g)
review=dict(status=g['status'],time=g['root_review_time'],source_files=g['source_files'],input_bindings=g['input_bindings'],gate_sha256=sha(H/'ROOT_GATE.json'),
 read_complete_source_tests_helper_boundary=True,generated_diagnostic_contracts=19,generated_IO_contracts=42,
 real_numeric_execution_at_review=False,new_fit_calls=0,outer_labels_authorized=0,
 limitations=['Teacher size, training members, preprocessing/calibration and earlier development exposure covary; same-row bridge removes query composition only',
 'TR-OOF predictions on B are retrospective own-refit diagnosis, never selection teacher or new selection objective',
 'Compressed ZIP can decompress skipped bytes; reader never numerically decodes forbidden payload positions'])
put(R/'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_SOURCE_GATE.json',review)
print(json.dumps(dict(status=g['status'],new_fit_calls=0)))
