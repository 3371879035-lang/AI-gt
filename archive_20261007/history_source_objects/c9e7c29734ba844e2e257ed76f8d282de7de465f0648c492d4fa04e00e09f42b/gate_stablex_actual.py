"""Root-only gate and one finite launch. Standard library/psutil; no numerical imports."""
import pathlib,json,hashlib,datetime,subprocess,sys,os
R=pathlib.Path(__file__).resolve().parents[1]
P=R/'model_dream/frozen_stablex_0422a20bf38d';H=P/'actual_engineering'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def put(p,v):
    with pathlib.Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
peer_path=R/'reviews/STABLE_X_SOURCE_INDEPENDENT_REVIEW.json';peer=read(peer_path)
assert peer['source_approved'] is True and peer.get('runtime_source_approved') is True, 'Peer source/runtime not both approved'
assert not peer.get('blockers',[]) and not peer.get('runtime_blockers',[])
assert sha(H/'run.py')=='fb0f9215344cff2a43265806843d91325b1bc12bf1603cdfe5f977640292fcc7'
assert not (H/'PAIR_START.json').exists() and not (H/'PRIVATE').exists(), 'No duplicate fitting'
assert not (P/'ROOT_GATE.json').exists() and not (H/'ROOT_GATE.json').exists(), 'Root gates already exist'
time=datetime.datetime.now(datetime.timezone.utc).isoformat()
manifest=read(P/'MANIFEST.json')
for rel,v in manifest['files'].items():assert sha(P/rel)==v['sha256'],rel
old=read(R/'model_dream/frozen_episodic_94131dfff7a6/actual_engineering/ROOT_GATE.json')
for rel,v in old['input_bindings'].items():assert sha(R/rel)==v,rel
audits={k:v for k,v in old['audit_bindings'].items() if k in {
    'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json',
    'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json',
    'reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json',
    'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json',
    'reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json'}}
for rel,v in audits.items():assert sha(R/rel)==v,rel
source_peer='reviews/STABLE_X_SOURCE_INDEPENDENT_REVIEW.json'
audits[source_peer]=sha(peer_path)
review=dict(status='ROOT_SOURCE_AND_CHANGED_RUNTIME_APPROVED_RESOURCE_PREFLIGHT_PENDING',time=time,
    source_sha256=sha(P/'source.py'),wrapper_sha256=sha(P/'main.py'),helper_sha256=sha(H/'run.py'),
    peer_sha256=sha(peer_path),source_manifest_sha256=sha(P/'MANIFEST.json'),
    root_read_current_source=True,root_read_changed_runtime_and_counter_adapter=True,
    ancestor_runtime_reused_hash_bound=True,seed=2026100309,seed_correction_before_any_fit=True,
    scientific_control='Same32step parent-affine predictor; frozen ownfitX reweighting versus uniform. One finite test, not a new independent architecture.',
    toy15_contracts_scope='Existing numerical toys; original resource receipt inadequate, not claimed resourcePASS',
    caller31_contracts_scope='stdlib AST/mock only; includes exact seed forwarding; not official training',
    limits=['All dev reused','Training origin differs from query teacher population','Finite rawX decorrelation is not independence','No official benefit claim','No fullfit/CSV/ZIP authorization'],
    original_worker_calls_max=4,training_primary_VJP_max=128,training_weight_VJP_max=256,
    training_VJP_max=384,diagnostic_VJPs=0,outer_labels_authorized=False,automatic_fit_retry=False)
review_path=R/'reviews/STABLE_X_ROOT_SOURCE_RUNTIME_REVIEW.json';put(review_path,review)
audits[str(review_path.relative_to(R)).replace('\\','/')]=sha(review_path)
s=dict(status='ROOT_APPROVED_ONE_BOUNDED_INTERNAL_PAIR',time=time,source_peer_approved=True,
    outer_labels_authorized=False,automatic_fit_retry=False,
    resource_contract=dict(native_threads=1,interop_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,total_core_cap=20,unknown_worker_gib=1.4),
    manifest_sha256=sha(P/'MANIFEST.json'),source_bindings={rel:sha(P/rel) for rel in ('source.py','main.py','PROTOCOL.json','GENERATED_REPORT.json')})
put(P/'ROOT_GATE.json',s)
names=set(manifest['files'])|{'MANIFEST.json','ROOT_GATE.json','runtime_contract.py','actual_engineering/run.py','actual_engineering/ANCESTRY_BINDINGS.json','actual_engineering/GENERATED_CALLER_REPORT.json'}
g=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=time,helper_sha256=sha(H/'run.py'),
    source_files={rel:sha(P/rel) for rel in sorted(names)},input_bindings=old['input_bindings'],audit_bindings=audits,
    parent_recipe_hash=old['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,
    root_verified_query_parent_excluded=True,source_peer_review=source_peer,
    runtime_peer_review=source_peer,seed=2026100309,worker_budget_gib=1.4,native_threads=1,
    preimport_minimum_gib=5.9,runtime_reserve_gib=5,total_logical_core_cap=20,arms=['uniform','decorrelated'],
    original_worker_fitcalls=4,max_optimizer_updates=128,max_training_weight_updates=256,max_training_VJPs=384,
    outer_labels_authorized=False,automatic_fit_retry=False)
put(H/'ROOT_GATE.json',g)
cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py')]
preflight=subprocess.run(cmd+['--preflight'],capture_output=True,text=True,encoding='utf-8')
put(H/'ROOT_PREFLIGHT.json',dict(time=time,exit_code=preflight.returncode,stdout=preflight.stdout,stderr=preflight.stderr,new_fit_calls=0))
if preflight.returncode:print('DEFERRED_OR_FAILED_PREFLIGHT; no actual fit');sys.exit(preflight.returncode)
if '--launch' not in sys.argv:print('SOURCE_GATE_PREFLIGHT_PASS; no launch');sys.exit(0)
import psutil
matches=[]
for proc in psutil.process_iter(['pid','exe','cmdline','create_time']):
    try:
        if str(H/'run.py').casefold() in [x.casefold() for x in (proc.info['cmdline'] or [])]:matches.append(proc.info)
    except (psutil.AccessDenied,psutil.NoSuchProcess):continue
assert not matches,'Exact caller already running'
assert not (H/'PAIR_START.json').exists()
log=(H/'ROOT_LAUNCH.log').open('x',encoding='utf-8')
child=subprocess.Popen(cmd+['--pair'],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R)
proc=psutil.Process(child.pid)
receipt=dict(status='LAUNCHED_NOT_COMPLETED',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=proc.pid,
    create_time=proc.create_time(),executable=proc.exe(),cmdline=proc.cmdline(),helper_sha256=sha(H/'run.py'),
    source_sha256=sha(P/'source.py'),root_gate_sha256=sha(H/'ROOT_GATE.json'),outer_labels_authorized=False,
    automatic_fit_retry=False)
put(R/'runtime/STABLE_X_ACTUAL_PROCESS.json',receipt);log.close();print(json.dumps(receipt,ensure_ascii=False))
