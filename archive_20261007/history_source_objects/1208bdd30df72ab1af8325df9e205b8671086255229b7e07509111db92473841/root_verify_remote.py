"""Read-only root verification of this crossfit nonce after its single publish.

Importing this module does not invoke Git, access the remote, or write a receipt.
The main function checks this nonce's 16 public payloads plus its manifest and
the actual main HEAD/index/tracked-dirty journal. It never fetches or mutates Git.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,os,subprocess,traceback

PUB=Path(__file__).resolve().parent
ROOT=Path(r'D:\AI+钢铁')
BARE=PUB.parent/'source.git'
REMOTE='https://github.com/3371879035-lang/AI-gt.git'
REF='refs/heads/codex/overnight-deep-20261003'
PREFIX='research/overnight_breakthrough_20261003/publication/append_crossfit_20261003_v1/'
MANIFEST_REPO_PATH=PREFIX+'PUBLIC_MANIFEST.json'
RUNTIME_NAMES=frozenset(('model.py','canonical_adapter.py','adapter.py','common.py','resource_gate.py','worker.py','controller.py','external_metric.py','policy.py','inherited_policy.py','prepare.py','protocol_test.py'))

def need(condition,message):
    if not condition:raise ValueError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def git(args,bare=False,raw=False):
    """Only fixed read operations supplied below; no shell or mutable index."""
    need(args and args[0] in ('ls-remote','show','diff-tree','cat-file','rev-parse','symbolic-ref','diff'),'Read-only Git operation')
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    for key in ('GIT_INDEX_FILE','GIT_DIR','GIT_WORK_TREE'):env.pop(key,None)
    process=subprocess.run(['git']+(['--git-dir',str(BARE)] if bare else [])+list(args),cwd=ROOT,env=env,
        capture_output=True,check=True,text=not raw,encoding=None if raw else 'utf-8')
    return process.stdout

def current_main_state():
    gd=Path(git(['rev-parse','--absolute-git-dir']).strip())
    names=set(git(['diff','--name-only','-z']).split('\0'))|set(git(['diff','--cached','--name-only','-z']).split('\0'))
    names.discard('')
    return dict(head=git(['rev-parse','HEAD']).strip(),symbolic_head=git(['symbolic-ref','HEAD']).strip(),
        index_sha256=sha(gd/'index'),tracked_dirty={name:sha(ROOT/name) if (ROOT/name).is_file() else None for name in sorted(names)})

def verify():
    need(PUB.name=='append_crossfit_20261003_v1','Only the new crossfit publication nonce')
    record=read(PUB/'REMOTE_RECORD.json');attempt=read(PUB/'PUBLISH_ATTEMPT.json')
    plan=read(PUB/'PUBLIC_PAYLOAD_PLAN.json');manifest=read(PUB/'MANIFEST.json')
    committed=read(PUB/'COMMITTED_PAYLOAD_GATE.json');privacy=read(PUB/'ROOT_SOURCE_PRIVACY_GATE.json')
    before=read(PUB/'ROOT_STATE_BEFORE.json');after=read(PUB/'ROOT_STATE_AFTER.json')

    need(plan['schema']=='crossfit_append_explicit_public_payload_plan_v1' and plan['remote']==REMOTE and plan['ref']==REF,'Exact crossfit plan/ref/remote')
    need(plan['source_and_aggregate_only'] and not plan['force_push'] and plan['root_privacy_gate_required'] and plan['root_remote_verification_required'],'Plan privacy/fast-forward requirements')
    need(plan['publisher_sha256']==sha(PUB/'publish.py'),'Current privacy-reviewed publisher source')
    files=plan['files'];need(len(files)==16 and len({entry['repo_path'] for entry in files})==16,'Unique exact16 payloads')
    expected={entry['repo_path']:entry['sha256'] for entry in files}
    expected_paths={PREFIX+'PUBLIC_AGGREGATE.json',PREFIX+'PUBLIC_SCOPE.txt',PREFIX+'publish.py'}
    expected_paths|={'research/overnight_breakthrough_20261003/crossfit_geometry_transfer_v1/snapshot/'+name for name in RUNTIME_NAMES}
    expected_paths.add('research/overnight_breakthrough_20261003/crossfit_geometry_transfer_v1/test_model.py')
    need(set(expected)==expected_paths,'Hard-coded crossfit public source/compact-aggregate whitelist')
    need(sum(entry['kind']=='frozen_crossfit_runtime_source' for entry in files)==12,'Exact12 frozen runtime Python sources')
    need({entry['kind'] for entry in files}=={'frozen_crossfit_runtime_source','gate_bound_toy_test_source','sanitized_public_aggregate','public_scope','isolated_source_aggregate_publisher'},'Only permitted public kinds')
    for entry in files:
        local=Path(entry['local_source']).resolve()
        need(local.is_relative_to(ROOT.resolve()) and local.relative_to(ROOT.resolve()).as_posix()==entry['repo_path'],'Local source stays at exact intended task path')
        need(sha(local)==entry['sha256'],'Current local payload SHA256 exact')
    need(privacy['passed'] and privacy['reviewer']=='root' and privacy['no_private_rows_labels_models_predictions_weights'],'Independent root privacy gate passed')
    need(privacy['publisher_sha256']==sha(PUB/'publish.py') and privacy['public_payload_plan_sha256']==sha(PUB/'PUBLIC_PAYLOAD_PLAN.json') and privacy['reviewed_files']==expected,'Root privacy gate binds every16 payloads and current plan')

    need(manifest['schema']=='crossfit_source_aggregate_fast_forward_v1' and manifest['source_and_aggregate_only'] and not manifest['private_artifacts_published'] and not manifest['force_push'],'Exact bounded crossfit manifest')
    public_files=[{key:entry[key] for key in ('repo_path','sha256','kind')} for entry in files]
    need(manifest['files']==public_files and manifest['root_source_privacy_gate_sha256']==sha(PUB/'ROOT_SOURCE_PRIVACY_GATE.json'),'Public manifest exact files and privacy binding')
    need(record['manifest_sha256']==sha(PUB/'MANIFEST.json') and record['privacy_gate_sha256']==sha(PUB/'ROOT_SOURCE_PRIVACY_GATE.json'),'Remote record exact manifest/privacy SHA256')
    need(record['remote_verified_by_publisher'] and record['remote_double_confirmed'] and record['all_payload_blob_SHA256_exact'] and record['root_head_index_tracked_dirty_preserved'] and not record['force_push'],'Publisher read-back/hash/journal assertions')
    need(record['root_independent_publication_verification_required'],'Separate root verification required')
    need(committed['passed'] and committed['all_committed_blob_SHA256_exact'] and committed['only_explicit_public_paths'] and committed['root_privacy_gate_sha256']==sha(PUB/'ROOT_SOURCE_PRIVACY_GATE.json'),'Exact committed payload gate')
    commit,parent=record['commit'],record['parent']
    need(attempt['commit']==commit and attempt['parent']==parent and committed['commit']==commit and committed['parent']==parent and manifest['actual_latest_remote_parent']==parent,'All new nonce journals refer to the same actual commit/parent')
    need(attempt['normal_fast_forward'] and not attempt['force_push'],'Single normal fast-forward attempt')
    expected[MANIFEST_REPO_PATH]=sha(PUB/'MANIFEST.json')
    need(record['checked_payload_paths']==committed['checked_payload_paths']==len(expected)==17,'16 payloads plus1 public manifest')
    need(before==after,'Actual publisher main-before/main-after journal identical')

    # Network is reached only here after all local publisher/journal checks.
    remote=git(['ls-remote','--heads',REMOTE,REF]).strip().split()
    need(remote==[commit,REF],'Actual intended remote branch currently equals published commit')
    need(git(['show','-s','--format=%P',commit],bare=True).strip()==parent,'Commit has exactly the actual latest remote parent')
    need(git(['rev-parse',commit+'^{tree}'],bare=True).strip()==attempt['tree'],'Publish-attempt tree exact')
    changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',parent,commit],bare=True).splitlines())
    need(changed and changed<=set(expected) and changed==set(attempt['changed_paths']),'Only explicit new-nonce public paths changed')
    for path,digest in expected.items():
        need(hashlib.sha256(git(['cat-file','blob',commit+':'+path],bare=True,raw=True)).hexdigest()==digest,'Committed blob SHA256 exact: '+path)
    need(current_main_state()==before,'Current main HEAD/index/all tracked dirty files match actual before journal')
    receipt=dict(passed=True,reviewer='root',verified_utc=datetime.now(timezone.utc).isoformat(),commit=commit,parent=parent,
        actual_remote_ref_current_exact=True,normal_fast_forward=True,force_push=False,
        public_payload_files=16,public_manifest_files=1,checked_payload_paths=17,all_payload_and_manifest_blob_SHA256_exact=True,
        main_HEAD_index_and_all_tracked_dirty_exact=True,source_and_compact_aggregate_only=True,
        private_rows_labels_weights_models_FITmemory_predictions_CSV_ZIP_not_published=True,
        remote_record_sha256=sha(PUB/'REMOTE_RECORD.json'),publish_attempt_sha256=sha(PUB/'PUBLISH_ATTEMPT.json'),
        public_payload_plan_sha256=sha(PUB/'PUBLIC_PAYLOAD_PLAN.json'),manifest_sha256=sha(PUB/'MANIFEST.json'),
        root_privacy_gate_sha256=sha(PUB/'ROOT_SOURCE_PRIVACY_GATE.json'),
        main_before_journal_sha256=sha(PUB/'ROOT_STATE_BEFORE.json'),main_after_journal_sha256=sha(PUB/'ROOT_STATE_AFTER.json'),
        root_verifier_source_sha256=sha(__file__),Git_mutations=0,old_nonce_executed=False)
    write(PUB/'ROOT_REMOTE_VERIFICATION.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))
    return receipt

if __name__=='__main__':
    try:verify()
    except Exception:
        write(PUB/'ROOT_REMOTE_VERIFICATION_FAILED.json',dict(passed=False,root_verifier_source_sha256=sha(__file__),traceback=traceback.format_exc()))
        raise
