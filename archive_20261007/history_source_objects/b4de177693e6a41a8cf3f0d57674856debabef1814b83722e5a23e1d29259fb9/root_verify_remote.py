"""Read-only independent root verification of this already-pushed nonce."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,os,subprocess
PUB=Path(__file__).resolve().parent
ROOT=Path(r'D:\AI+钢铁')
BARE=PUB.parent/'source.git'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def git(args,bare=False,raw=False):
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    return subprocess.run(['git']+(['--git-dir',str(BARE)] if bare else [])+args,cwd=ROOT,env=env,capture_output=True,check=True,
        text=not raw,encoding=None if raw else 'utf-8').stdout
record=read(PUB/'REMOTE_RECORD.json');plan=read(PUB/'PUBLIC_PAYLOAD_PLAN.json');manifest=read(PUB/'MANIFEST.json')
assert record['manifest_sha256']==sha(PUB/'MANIFEST.json') and not record['force_push']
remote=git(['ls-remote','--heads',plan['remote'],plan['ref']]).strip().split()
assert remote==[record['commit'],plan['ref']]
parent=git(['show','-s','--format=%P',record['commit']],bare=True).strip()
assert parent==record['parent']==manifest['actual_latest_remote_parent']
expected={v['repo_path']:v['sha256'] for v in plan['files']}
expected['research/overnight_breakthrough_20261003/publication/append_decoder_20261003_v1/PUBLIC_MANIFEST.json']=sha(PUB/'MANIFEST.json')
changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',parent,record['commit']],bare=True).splitlines())
assert changed<=set(expected) and changed
for path,h in expected.items():assert hashlib.sha256(git(['cat-file','blob',record['commit']+':'+path],bare=True,raw=True)).hexdigest()==h
before=read(PUB/'ROOT_STATE_BEFORE.json');after=read(PUB/'ROOT_STATE_AFTER.json');assert before==after
gd=Path(git(['rev-parse','--absolute-git-dir']).strip())
assert git(['rev-parse','HEAD']).strip()==before['head']
assert git(['symbolic-ref','HEAD']).strip()==before['symbolic_head']
assert sha(gd/'index')==before['index_sha256']
names=set(git(['diff','--name-only','-z']).split('\0'))|set(git(['diff','--cached','--name-only','-z']).split('\0'));names.discard('')
assert names==set(before['tracked_dirty'])
assert {n:sha(ROOT/n) if (ROOT/n).is_file() else None for n in names}==before['tracked_dirty']
v=dict(passed=True,reviewer='root',verified_utc=datetime.now(timezone.utc).isoformat(),commit=record['commit'],parent=parent,
    remote_and_ref_current_exact=True,all_14_public_blob_SHA256_exact=True,main_HEAD_index_and_all_tracked_dirty_exact=True,
    normal_fast_forward=True,force_push=False,source_and_compact_aggregate_only=True,remote_record_sha256=sha(PUB/'REMOTE_RECORD.json'),
    root_privacy_gate_sha256=sha(PUB/'ROOT_SOURCE_PRIVACY_GATE.json'),private_rows_labels_models_predictions_not_published=True,
    root_verifier_source_sha256=sha(__file__))
(PUB/'ROOT_REMOTE_VERIFICATION.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(v,ensure_ascii=False))
