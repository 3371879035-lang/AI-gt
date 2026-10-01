"""Publish only task sources/aggregate evidence with an isolated Git index."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile
from common import ROOT,read,write,sha
REPO=ROOT.parents[1]
BRANCH='codex/t2-contrast-dream-20261001'
PARENT='codex/learned-dream-20261001'
def git(*args,env=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError('Git '+args[0]+': '+p.stderr)
    return p.stdout.strip()
def run():
    if (ROOT/'GITHUB_RECORD.json').exists():raise FileExistsError('Publication already recorded')
    head=git('rev-parse','HEAD');indexpath=Path(git('rev-parse','--git-path','index'))
    if not indexpath.is_absolute():indexpath=REPO/indexpath
    originalindex=sha(indexpath);tracked=git('status','--porcelain','-uno');staged=git('diff','--cached','--name-only')
    parent=git('rev-parse',PARENT)
    if parent!='92df857a4c454ede147a0c399b613421f131db3d':raise ValueError('Unexpected publication parent')
    if git('ls-remote','--heads','origin','refs/heads/'+BRANCH):raise RuntimeError('Ref already exists remotely; do not replace')
    paths=[];search=ROOT.parent/'self_dream_t2_20261001'
    for folder in (search,ROOT):
        paths+=list(folder.glob('*.py'));paths+=list(folder.glob('*.md'))
        paths+=list((folder/'snapshots/frozen').glob('*.py'))
        for name in ('PUBLIC_SESSION.json','REPORT.json','JOINT_REPORT.json','REPORT.txt','COHERENCE_REPORT.json','SEED_CHECK_REPORT.json','ENGINEERING_CHECKS.json'):
            if (folder/name).exists():paths.append(folder/name)
    paths+=list((search/'controllers').glob('*_TREE.json'))
    paths+=list((search/'controllers').glob('*_DECISION.json'))
    paths+=list((search/'controllers').glob('*PROGRAM_DREAM.json'))
    paths+=list((ROOT/'controllers').glob('*_PARENT_MATCH.json'))
    # Preserve curves/actual node measurements without any row-level predictions.
    aggregate=search/'SEARCH_AGGREGATES.json';write(aggregate,[read(p) for p in (search/'results').glob('*/RESULT.json')]);paths.append(aggregate)
    dep=ROOT.parent/'overnight_20260930';paths +=[dep/'canonical_parent.py',dep/'legacy_parent_protocol.py',dep/'canonical_source/SOURCE_MANIFEST.json']
    paths +=[dep/'canonical_source'/n for n in read(dep/'canonical_source/SOURCE_MANIFEST.json')]
    names=sorted({p.relative_to(REPO).as_posix() for p in paths})
    if any(Path(n).suffix in ('.npz','.npy','.pt','.pkl','.csv','.zip') for n in names):raise ValueError('Private data/model selected for publication')
    fd,tmp=tempfile.mkstemp(prefix='t2-contrast-index-',suffix='.idx',dir=ROOT);os.close(fd);Path(tmp).unlink()
    env=os.environ.copy();env['GIT_INDEX_FILE']=tmp
    try:
        git('read-tree',parent,env=env)
        for n in names:
            # Never silently replace a file from the parent branch.
            old=git('ls-tree',parent,'--',n)
            if old and old.split()[2]!=git('hash-object',n):raise ValueError('Existing branch dependency differs: '+n)
        git('add','--',*names,env=env);tree=git('write-tree',env=env)
        msg=ROOT/'publication-message.txt'
        msg.write_text('Add T2 expert-contrast discovery and matched local verification\n\nCold-fit FIT-only T2 teachers and OOF error targets, then learn residual structures with real-feedback branching/batching/stopping replay. Record frozen outer checks, a repeated-development Product sign/magnitude PC ablation, and all three confirmation seeds. Preserve unchanged deployment artifacts and label boundaries. Publish source and aggregate evidence only.\n',encoding='utf-8')
        commit=git('commit-tree',tree,'-p',parent,'-F',str(msg),env=env)
        git('update-ref','refs/heads/'+BRANCH,commit,'0'*40)
        git('push','origin',commit+':refs/heads/'+BRANCH)
        remote=git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]
        if remote!=commit:raise ValueError('Remote verification mismatch')
        if git('rev-parse','HEAD')!=head or sha(indexpath)!=originalindex or git('status','--porcelain','-uno')!=tracked or git('diff','--cached','--name-only')!=staged:
            raise RuntimeError('Main checkout/index changed; investigate without restoring')
        write(ROOT/'GITHUB_RECORD.json',{'branch':BRANCH,'commit':commit,'remote_verified':True,
            'main_checkout_index_and_tracked_dirt_preserved':True,'source_and_aggregate_evidence_only':True,'files':names})
        print(json.dumps({'branch':BRANCH,'commit':commit,'remote_verified':True,'files':len(names)}))
    finally:Path(tmp).unlink(missing_ok=True)
if __name__=='__main__':run()
