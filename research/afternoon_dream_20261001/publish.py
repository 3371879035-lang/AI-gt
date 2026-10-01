"""Publish this session's source/aggregate evidence without touching main index."""
from pathlib import Path
import os,subprocess,tempfile
from common import ROOT,read,write,sha
REPO=ROOT.parents[1]
BRANCH='codex/t2-reliability-context-20261001'
PARENT='3f34ac4708355fb8f5bbb86bb3357fcd56a837d1'

def git(*args,env=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()

def run():
    if (ROOT/'GITHUB_RECORD.json').exists():raise FileExistsError('Already published')
    head=git('rev-parse','HEAD');idx=Path(git('rev-parse','--git-path','index'))
    if not idx.is_absolute():idx=REPO/idx
    old_index=sha(idx);dirt=git('status','--porcelain','-uno');staged=git('diff','--cached','--name-only')
    if git('ls-remote','--heads','origin','refs/heads/'+BRANCH):raise RuntimeError('Remote branch already exists; do not overwrite')
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list((ROOT/'snapshots/frozen').glob('*.py'))
    for name in ('SETTINGS.json','SUPERVISOR.txt','REPORT.json','REPORT.txt','ENGINEERING_CHECKS.json','FINAL_REPORT.json','PUBLIC_SESSION.json','STOPPED_AT_DEADLINE.json'):
        if (ROOT/name).exists():paths.append(ROOT/name)
    for pattern in ('*_TREE.json','*_DECISION.json','*_POLICY_REPLAY.json','*_DATA_ISOLATION.json'):
        paths+=list((ROOT/'controllers').glob(pattern))
    aggregate=ROOT/'SEARCH_AGGREGATES.json';write(aggregate,[read(p) for p in (ROOT/'results').glob('*/RESULT.json')]);paths.append(aggregate)
    names=sorted({p.relative_to(REPO).as_posix() for p in paths})
    if any(Path(n).suffix in ('.npz','.pkl','.pt','.npy','.zip','.csv') for n in names):raise ValueError('Private row-level artefact selected')
    fd,tmp=tempfile.mkstemp(prefix='afternoon-index-',dir=ROOT);os.close(fd);Path(tmp).unlink();env=os.environ.copy();env['GIT_INDEX_FILE']=tmp
    try:
        git('read-tree',PARENT,env=env);git('add','--',*names,env=env);tree=git('write-tree',env=env)
        body=ROOT/'publication-message.txt';body.write_text('Add bounded T2 reliability and residual-context exploration\n\nRecord lawful multi-size OOF teachers, isolated nested residual contexts, matched local controls and model-generated structure/policy feedback. Publish source and aggregate evidence only; preserve deployment and main checkout.\n','utf-8')
        commit=git('commit-tree',tree,'-p',PARENT,'-F',str(body),env=env);git('update-ref','refs/heads/'+BRANCH,commit,'0'*40)
        git('push','origin',commit+':refs/heads/'+BRANCH)
        if git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]!=commit:raise RuntimeError('Remote mismatch')
        if git('rev-parse','HEAD')!=head or sha(idx)!=old_index or git('status','--porcelain','-uno')!=dirt or git('diff','--cached','--name-only')!=staged:raise RuntimeError('Main changed; investigate without restoring')
        write(ROOT/'GITHUB_RECORD.json',{'branch':BRANCH,'commit':commit,'remote_verified':True,'main_index_and_dirt_preserved':True,'source_and_aggregate_only':True,'files':names})
        print(commit)
    finally:Path(tmp).unlink(missing_ok=True)
if __name__=='__main__':run()
