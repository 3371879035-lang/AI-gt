"""Stdlib final artifact binding. No actual helper/data/model execution."""
import ast,hashlib,json,pathlib
H=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
for name in ('GENERATED_TEST_REPORT.json','SYNTHETIC_REPORT.json'):
    assert json.loads((H/name).read_text('utf-8'))['source_sha256']==sha(H/'main.py')
assert json.loads((H/'actual_engineering/GENERATED_REPLAY_REPORT.json').read_text('utf-8'))['helper_sha256']==sha(H/'actual_engineering/run.py')
anc=json.loads((H/'actual_engineering/ANCESTRY_BINDINGS.json').read_text('utf-8'))
for item in anc['components']:
    assert sha(pathlib.Path(item['source']))==item['source_sha256']
    if item['exact_copy']:assert sha(H/item['destination'])==item['source_sha256']
static={}
for p in H.rglob('*.py'):
    ast.parse(p.read_text('utf-8'));static[str(p.relative_to(H)).replace('\\','/')]=sha(p)
write(H/'SOURCE_REVIEW.json',dict(status='SOURCE_ONLY_WITH_GENERATED_AND_SYNTHETIC_PASS',static_AST=static,official_fit_calls=0,official_target_decodes=0,official_checkpoint_loads=0,helper_executions=0,actual_cold_children=0,main_sha256=sha(H/'main.py'),helper_sha256=sha(H/'actual_engineering/run.py'),scientific_efficacy_unknown=True,generated_scope='Algebra/static/fake-stage only',synthetic_scope='Two4update ownrefit arms plus32epoch selection→ownrefit0; no actual data/fresh child',private_history_not_for_publication=True))
manifest=dict(status='SOURCE_ONLY_READY_FOR_ROOT_REVIEW_NOT_ACTUAL',main_sha256=sha(H/'main.py'),helper_sha256=sha(H/'actual_engineering/run.py'),proposal_sha256=sha(H/'PROPOSAL.json'),generated_report_sha256=sha(H/'GENERATED_TEST_REPORT.json'),synthetic_report_sha256=sha(H/'SYNTHETIC_REPORT.json'),v3_replay_report_sha256=sha(H/'actual_engineering/GENERATED_REPLAY_REPORT.json'),files={str(p.relative_to(H)).replace('\\','/'):sha(p) for p in H.rglob('*') if p.is_file() and p.name!='MANIFEST.json'})
write(H/'MANIFEST.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2))
