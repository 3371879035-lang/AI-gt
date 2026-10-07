"""Create concrete bounded removal targets only after BOTH local and remote backup proof."""
import json,os,hashlib,subprocess,collections,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOTS={('AI+钢铁'+(str(i) if i else '')):Path('D:/AI+钢铁'+(str(i) if i else '')) for i in range(6)}
local=json.loads((BASE/'LOCAL_BACKUP_VERIFIED.json').read_text(encoding='utf-8'))
remote=json.loads((BASE/'REMOTE_BACKUP_VERIFIED.json').read_text(encoding='utf-8'))
push=json.loads((BASE/'SOURCE_PUSH_VERIFIED.json').read_text(encoding='utf-8'))
restore=json.loads((BASE/'REMOTE_RESTORE_VERIFIED.json').read_text(encoding='utf-8'))
assert local['passed'] and remote['passed'] and remote['all_remote_sha256_verified'] and push['passed'] and restore['passed']
uploaded={x['name']:x for x in remote['assets']}
assert all(uploaded[x['name']]['sha256']==x['sha256'] and uploaded[x['name']]['verified'] for x in local['assets'])
inventory={(r['root'],r['relative']):r for r in (json.loads(x) for x in (BASE/'FILE_INVENTORY.jsonl').open(encoding='utf-8'))}
snapshot={(r['root'],r['relative']):r for r in (json.loads(x) for x in (BASE/'SNAPSHOT_FILES.jsonl').open(encoding='utf-8'))}
omitted={(r['root'],r['relative']):r for r in (json.loads(x) for x in (BASE/'OMITTED_REINSTALLABLE.jsonl').open(encoding='utf-8'))}
tracked=set(subprocess.run(['git','-C',str(ROOTS['AI+钢铁']),'ls-files','-z'],capture_output=True,check=True).stdout.decode('utf-8').split('\x00'))
preserved=[ROOTS['AI+钢铁']/'.git',ROOTS['AI+钢铁']/'决赛',ROOTS['AI+钢铁5']/'复赛提交文档',ROOTS['AI+钢铁5']/'官方数据_本地验证用',ROOTS['AI+钢铁5']/'AIC-2026-53177580-求放过-复赛-张一涵-作品材料',ROOTS['AI+钢铁5']/'评审复现_精简包从零_20261007_163655_fa3c5b'/'venv',ROOTS['AI+钢铁5']/'解压诊断_20261007_211345'/'evidence',Path((BASE/'CURRENT_SUBMISSION_AUDIT.txt').read_text(encoding='utf-8'))]
root_main_targets={'research','work','repro_repo','codex_repro','AI+钢铁4','archive','releases','_ztest','.pytest_cache'}
preserved_strings=tuple(os.path.normcase(str(p)) for p in preserved)
targets=[];skips=[]
def keep(p,root):
    # Equivalent directory-boundary test without constructing every Path parent
    # repeatedly for each of the hundreds of thousands of files.
    full=os.path.normcase(str(p))
    if any(full==a or full.startswith(a+os.sep) for a in preserved_strings):return True
    if root.name=='AI+钢铁' and p.relative_to(root).as_posix() in tracked:return True
    return False
def recoverable(p,root):
    key=(root.name,p.relative_to(root).as_posix());r=inventory.get(key)
    if not r:return False,'not_in_original_inventory'
    st=p.stat(follow_symlinks=False)
    if st.st_size!=r['bytes'] or st.st_mtime_ns!=r['mtime_ns']:
        expected=snapshot.get(key)
        if not expected:return False,'changed_omitted_dependency'
        h=hashlib.sha256()
        with p.open('rb') as f:
            while data:=f.read(4*1024*1024):h.update(data)
        if h.hexdigest()!=expected['sha256']:return False,'changed_since_backup'
    if key in snapshot:return True,'remote_snapshot'
    if key in omitted:
        reason=omitted[key]['reason']
        if reason.startswith('reinstallable_environment:') or reason=='disposable_python_cache':return True,reason
        if reason.startswith('git_internals_') and not (root.name=='AI+钢铁' and '.git'==p.relative_to(root).parts[0]):return True,'git_bundle_and_worktree_snapshot'
    return False,'not_backed_up'
def visit(p,root):
    if keep(p,root):return False,0,0
    if p.is_symlink() or p.is_junction():skips.append({'path':str(p),'reason':'link'});return False,0,0
    if p.is_file():
        good,reason=recoverable(p,root)
        if not good:skips.append({'path':str(p),'reason':reason});return False,0,0
        targets.append({'path':str(p),'root':str(root),'kind':'file','bytes':p.stat().st_size,'files':1,'reason':reason});return True,p.stat().st_size,1
    start=len(targets);allgood=True;size=0;count=0
    for child in p.iterdir():
        good,b,n=visit(child,root);allgood=allgood and good;size+=b;count+=n
    if allgood:
        del targets[start:]
        targets.append({'path':str(p),'root':str(root),'kind':'directory','bytes':size,'files':count,'reason':'all_descendants_in_snapshot_or_reinstallable'})
    return allgood,size,count
for name,root in ROOTS.items():
    for p in list(root.iterdir()):
        if p.name=='.git':continue
        if p.is_dir():
            if name=='AI+钢铁' and p.name not in root_main_targets:continue
            visit(p,root)
        elif p.suffix.lower() in ('.zip','.tar','.gz','.tgz','.npy','.npz','.pt','.pkl','.joblib') and p.stat().st_size>2*1024*1024:
            visit(p,root)
package=ROOTS['AI+钢铁5']/'复赛提交文档'/'AIC-2026-53177580-求放过-复赛-张一涵-作品材料.zip'
assert hashlib.sha256(package.read_bytes()).hexdigest()=='eca9ffc1d54246a8bfa2e85e3fd36f74fab06bc62e2043ed06345b83aacf86d3'
baseline=ROOTS['AI+钢铁']/'决赛/experiments/baseline_initial_check/result.csv'
assert hashlib.sha256(baseline.read_bytes()).hexdigest()=='bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
plan={'backup_and_source_push_verified':True,'remote_release':remote['release_url'],'allowed_roots':[str(p) for p in ROOTS.values()],'preserved_paths':[str(p) for p in preserved],'targets':targets,'skipped':skips,'target_bytes':sum(t['bytes'] for t in targets),'target_files':sum(t['files'] for t in targets),'created_unix':time.time(),'primary_git_tracked_paths_retained':True,'primary_git_metadata_retained':True}
(BASE/'CLEANUP_PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in plan.items() if k not in ('targets','skipped')},ensure_ascii=False,indent=2));print('targets',len(targets),'skipped',len(skips),flush=True)
