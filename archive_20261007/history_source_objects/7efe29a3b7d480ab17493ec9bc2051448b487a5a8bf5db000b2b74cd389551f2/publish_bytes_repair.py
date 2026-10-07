"""Preserve the original source bytes after Git's default text normalization.

Original published commit/records stay intact. This is one new fast-forward
repair nonce, using explicit --no-filters and a before-push full blob gate.
"""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,uuid,time
ROOT=Path(r'D:\AI+钢铁');TASK=ROOT/'research/overnight_breakthrough_20261003';PUB=Path(__file__).resolve().parent
ORIGINAL=PUB.parent/'append_causal_20261003_v1';BARE=PUB.parent/'source.git'
PREFIX='research/overnight_breakthrough_20261003/publication/append_causal_20261003_bytes_repair/'
REMOTE='https://github.com/3371879035-lang/AI-gt.git';REF='refs/heads/codex/overnight-deep-20261003'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def need(x,m):
    if not x:raise ValueError(m)
def git(args,bare=False,index=False,raw=False):
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    if index:env['GIT_INDEX_FILE']=str(PUB/'repair.index')
    p=subprocess.run(['git']+(['--git-dir',str(BARE)] if bare else [])+list(args),cwd=ROOT,env=env,capture_output=True,text=not raw,encoding=None if raw else 'utf-8',check=True)
    return p.stdout
def remote():
    rows=git(['ls-remote','--heads',REMOTE,REF]).strip().splitlines();need(len(rows)==1,'Actual remote ref');h,r=rows[0].split();need(r==REF,'Remote branch');return h
def state():
    gd=Path(git(['rev-parse','--absolute-git-dir']).strip());names=set(git(['diff','--name-only','-z']).split('\0'))|set(git(['diff','--cached','--name-only','-z']).split('\0'));names.discard('')
    return dict(head=git(['rev-parse','HEAD']).strip(),symbolic_head=git(['symbolic-ref','HEAD']).strip(),index_sha256=sha(gd/'index'),tracked_dirty={n:sha(ROOT/n) if(ROOT/n).is_file() else None for n in sorted(names)})
def run():
    need(not(PUB/'MANIFEST.json').exists() and not(PUB/'PUBLISH_ATTEMPT.json').exists(),'New repair nonce executed once only')
    original=read(ORIGINAL/'REMOTE_RECORD.json');failed=read(ORIGINAL/'COMMITTED_PAYLOAD_GATE_FAILED.json');m=read(ORIGINAL/'MANIFEST.json')
    need(original['remote_double_confirmed'] and failed['semantic_text_equivalence_passed'] and failed['mismatched_count']==16,'Known bounded text-only repair')
    before=state();need(before==read(ORIGINAL/'ROOT_STATE_AFTER.json'),'Root HEAD/index/tracked dirty preserved')
    write(PUB/'ROOT_STATE_BEFORE.json',before);nonce=str(uuid.uuid4());files=list(m['files'])
    files.append(dict(repo_path='research/overnight_breakthrough_20261003/publication/append_causal_20261003_v1/PUBLIC_MANIFEST.json',sha256=sha(ORIGINAL/'MANIFEST.json'),kind='original_public_manifest'))
    stage=PUB/'staged'
    for row in files:
        src=ORIGINAL/'staged'/row['repo_path'];need(sha(src)==row['sha256'],'Original fixed byte payload unchanged');dst=stage/row['repo_path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    public=dict(schema='public_source_bytes_repair_v1',original_commit=original['commit'],original_manifest_sha256=sha(ORIGINAL/'MANIFEST.json'),
        original_payload_count=38,CRLF_to_LF_only_mismatched_count=16,semantic_text_equivalence_verified=True,
        source_or_model_semantics_changed=False,running_frozen_sources_changed=False,private_artifacts_added=False,
        scope='Restore exact already-approved frozen source/aggregate bytes with explicit Git hash-object --no-filters. Preserve the original publication and failed byte-gate records.',
        new_score_claim=False,root_checkout_or_index_changed=False,force_push=False)
    publicpath=PUB/'generated/PUBLIC_BYTES_REPAIR.json';write(publicpath,public)
    note=PUB/'generated/PUBLIC_BYTES_REPAIR_README.txt';note.write_text('The earlier source-only commit preserved textual content, but Git default text filtering normalized16 of38 prepared files fromCRLF toLF.\nThis new normal fast-forward commit preserves exact approved source bytes using hash-object --no-filters and checks every committed blob before pushing.\nThe original publication records and failure receipt remain unchanged. No model/risk/source logic, running snapshot, private data or official score claim is changed.\n',encoding='utf-8')
    for src,name,kind in((publicpath,'PUBLIC_BYTES_REPAIR.json','compact_public_repair'),(note,'PUBLIC_BYTES_REPAIR_README.txt','public_repair_scope'),(Path(__file__),'publish_bytes_repair.py','isolated_no_filters_publisher')):
        n=PREFIX+name;dst=stage/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);files.append(dict(repo_path=n,sha256=sha(dst),kind=kind))
    base=remote();git(['fetch','--depth=1','origin',REF],bare=True);need(git(['rev-parse','FETCH_HEAD'],bare=True).strip()==base,'Actual latest remote changed during fetch')
    manifest=dict(schema='explicit_rawbytes_fast_forward_repair_whitelist_v1',nonce=nonce,parent_actual_remote=base,original_commit=original['commit'],files=files,
        original_failure_receipt_sha256=sha(ORIGINAL/'COMMITTED_PAYLOAD_GATE_FAILED.json'),source_scope_unchanged=True,new_private_artifacts=False,force_push=False)
    write(PUB/'MANIFEST.json',manifest);mn=PREFIX+'PUBLIC_REPAIR_MANIFEST.json';write(stage/mn,manifest)
    expected={r['repo_path']:r['sha256'] for r in files};expected[mn]=sha(PUB/'MANIFEST.json');git(['read-tree',base],bare=True,index=True)
    for n,h in sorted(expected.items()):
        need(sha(stage/n)==h,'Prepared raw byte identity');blob=git(['hash-object','--no-filters','-w',str(stage/n)],bare=True).strip();git(['update-index','--add','--cacheinfo','100644,'+blob+','+n],bare=True,index=True)
    tree=git(['write-tree'],bare=True,index=True).strip();msg=PUB/'COMMIT_MESSAGE.txt';msg.write_text('Preserve exact frozen source bytes in causal continuation backup\n\nRepair only Git CRLF text filtering, with an explicit no-filters isolated index and full committed-blob SHA256 gate. No scientific or running source change.\n',encoding='utf-8')
    commit=git(['commit-tree',tree,'-p',base,'-F',str(msg)],bare=True).strip()
    changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',base,commit],bare=True).splitlines());need(changed and changed<=set(expected),'Only explicit repair whitelist')
    for n,h in expected.items():need(hashlib.sha256(git(['cat-file','blob',commit+':'+n],bare=True,raw=True)).hexdigest()==h,'Committed raw bytes mismatch '+n)
    gate=dict(passed=True,all_committed_payload_SHA256_exact=True,original_38_payload_bytes_exact=True,checked_paths=len(expected),commit=commit,parent=base,no_model_semantics_changed=True)
    write(PUB/'COMMITTED_PAYLOAD_GATE.json',gate);need(remote()==base,'Remote moved before normal push')
    write(PUB/'PUBLISH_ATTEMPT.json',dict(nonce=nonce,commit=commit,parent=base,tree=tree,normal_fast_forward=True,changed_paths=sorted(changed)))
    result=git(['push','origin',commit+':'+REF],bare=True);(PUB/'PUSH_STDOUT.txt').write_text(result,encoding='utf-8')
    c1=remote();c2=remote();need(c1==commit==c2,'Two independent remote ref confirmations')
    after=state();write(PUB/'ROOT_STATE_AFTER.json',after);need(after==before,'Root preservation after exact rawbytes repair')
    record=dict(remote_verified=True,remote_double_confirmed=True,all_committed_payload_SHA256_exact=True,commit=commit,parent=base,original_commit=original['commit'],nonce=nonce,
        confirmed_remote_reads=[c1,c2],changed_paths=sorted(changed),checked_payload_paths=len(expected),manifest_sha256=sha(PUB/'MANIFEST.json'),
        root_head_index_tracked_dirty_preserved=True,force_push=False,publication_epoch=time.time(),new_score_claim=False,
        commit_url='https://github.com/3371879035-lang/AI-gt/commit/'+commit,public_manifest_url='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+mn)
    write(PUB/'REMOTE_RECORD.json',record);print(json.dumps(record,ensure_ascii=False))
if __name__=='__main__':run()
