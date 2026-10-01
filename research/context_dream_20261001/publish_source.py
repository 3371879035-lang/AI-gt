"""Publish task-owned code and aggregate results with a separate Git index."""
from pathlib import Path
import hashlib,json,os,subprocess
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
BRANCH='codex/context-dream-20261001';PARENT_BRANCH='codex/overnight-20261001'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args,env=None,input=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,input=input,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()
def main():
    if (ROOT/'RUNNER.lock').exists():raise RuntimeError('Live runner')
    head=git('rev-parse','HEAD');branch=git('branch','--show-current');dirty=git('diff','--name-status');staged=git('diff','--cached','--name-status')
    index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=REPO/index
    original_index_hash=sha(index)
    if git('ls-remote','--heads','origin',BRANCH):raise RuntimeError('Publication branch already exists: inspect instead of overwrite')
    parent=git('ls-remote','--heads','origin',PARENT_BRANCH).split()[0]
    if git('rev-parse',f'refs/heads/{PARENT_BRANCH}')!=parent:raise RuntimeError('Remote parent differs from local frozen source branch')
    files=list(ROOT.glob('*.py'))+list((ROOT/'snapshots').glob('R0*/*.py'))+list((ROOT/'proposals').glob('R0*.json'))
    for name in ['README.txt','REPORT.txt','SESSION.json','SUMMARY.json','POLICY_AND_EDIT_HISTORY.json','BASELINE_IDENTITY.json',
                 'R01_REVIEW.json','R02_REVIEW.json','R03_REVIEW.json','R01_DISCOVERY_TREE.json','R02_DISCOVERY_TREE.json','R03_DISCOVERY_TREE.json']:
        files.append(ROOT/name)
    names=sorted({p.relative_to(REPO).as_posix() for p in files})
    if any('/data/' in p or '/results/' in p or p.endswith(('.npz','.pt','.csv','.zip')) for p in names):raise ValueError('Do not publish private row-level data or learned banks')
    alternate=ROOT/'publication.index'
    if alternate.exists():raise RuntimeError('Previous index exists; do not overwrite')
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate))
    git('read-tree',parent,env=env);git('add','--',*names,env=env);tree=git('write-tree',env=env)
    changes=set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree,env=env).splitlines())
    if not changes or not changes<=set(names):raise ValueError('Unexpected publication files')
    message='Record scratch context-learning trials and feedback-driven structural changes\n\nEvaluate global/retrieved Attention, conditional regression and feature-wise function priors on matching local T2 partitions. Preserve three evidence-driven decision rounds and 30 fold evaluations including controls, with no promoted candidate. Record isolation tests, finite source snapshots and limited observed-branch replay. Publish code and aggregate evidence only; exclude official data, row predictions and learned reference banks.\n'
    commit=git('commit-tree',tree,'-p',parent,input=message)
    git('update-ref',f'refs/heads/{BRANCH}',commit,'0'*40);git('push','origin',f'{BRANCH}:refs/heads/{BRANCH}')
    if git('ls-remote','--heads','origin',BRANCH).split()[0]!=commit:raise RuntimeError('Remote commit not verified')
    if git('rev-parse','HEAD')!=head or git('branch','--show-current')!=branch or sha(index)!=original_index_hash or git('diff','--name-status')!=dirty or git('diff','--cached','--name-status')!=staged:raise RuntimeError('Main checkout/index changed')
    record={'branch':BRANCH,'commit':commit,'remote_verified':True,'main_checkout_and_index_preserved':True,
            'published_files':names,'no_raw_data_or_model_banks_published':True}
    (ROOT/'GITHUB_RECORD.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n','utf-8')
    alternate.unlink();print(json.dumps({k:record[k] for k in ('branch','commit','remote_verified','main_checkout_and_index_preserved')},indent=2))
if __name__=='__main__':main()
