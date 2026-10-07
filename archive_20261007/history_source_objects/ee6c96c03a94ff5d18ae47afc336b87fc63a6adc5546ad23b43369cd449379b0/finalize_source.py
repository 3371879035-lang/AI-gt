"""Hash source and current resource-blocked evidence; no scientific imports."""
import ast,ctypes,hashlib,json,pathlib
H=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
class S(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
v=S();v.length=ctypes.sizeof(v);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v))
write(H/'SYNTHETIC_REPORT.json',dict(status='RESOURCE_BLOCKED_BEFORE_ANY_SYNTHETIC_FIT',source_sha256=sha(H/'main.py'),test_sha256=sha(H/'synthetic_contracts.py'),groups_passed=0,groups_authored=10,synthetic_fits=0,actual_official_fits=0,official_data_or_models_loaded=False,attempt1='Test imported numeric libraries before main own5.9GiB admission; main blocked before fit',attempt2='After correcting load order initial5.9GiB test gate blocked before numeric import',available_gib_at_finalization=v.avail/2**30,no_wait=True,no_threshold_relaxation=True,tests_not_completed=True))
static={}
for p in H.rglob('*.py'):
    ast.parse(p.read_text('utf-8'));static[str(p.relative_to(H))]=sha(p)
write(H/'SOURCE_REVIEW.json',dict(status='SOURCE_ONLY_STATIC_VALID_SYNTHETIC_RESOURCE_BLOCKED',static_AST=static,actual_helper_executed=False,actual_official_fits=0,test_numeric_effect_verified=False,private_history_not_public=True,gate_required=True))
files={str(p.relative_to(H)).replace('\\','/'):sha(p) for p in H.rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
manifest=dict(status='SOURCE_ONLY_SYNTHETIC_RESOURCE_BLOCKED_ROOT_REVIEW_REQUIRED',main_sha256=sha(H/'main.py'),engineering_helper_sha256=sha(H/'actual_engineering/run.py'),proposal_sha256=sha(H/'PROPOSAL.json'),synthetic_report_sha256=sha(H/'SYNTHETIC_REPORT.json'),files=files)
write(H/'MANIFEST.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2))
