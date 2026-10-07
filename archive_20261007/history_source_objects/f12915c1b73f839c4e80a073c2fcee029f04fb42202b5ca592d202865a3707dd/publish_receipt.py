"""Publish the correctly attributed failure and review, preserving the checkout."""
from pathlib import Path
import subprocess,json,os,hashlib
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];BRANCH='codex/five-candidates-20260930'
def git(*args,env=None,input=None):return subprocess.run(['git',*args],cwd=REPO,env=env,input=input,text=True,encoding='utf-8',capture_output=True,check=True).stdout.strip()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    head=git('rev-parse','HEAD');branch=git('branch','--show-current');dirty=git('diff','--name-status');staged=git('diff','--cached','--name-status')
    real=Path(git('rev-parse','--git-path','index'));real=real if real.is_absolute() else REPO/real;before=sha(real)
    parent=git('rev-parse',f'refs/heads/{BRANCH}');assert git('ls-remote','--heads','origin',BRANCH).split()[0]==parent
    files=[p for p in ROOT.iterdir() if p.suffix in ('.py','.json') and p.name!='GITHUB_RECORD.json']
    names=[p.relative_to(REPO).as_posix() for p in files];alternate=ROOT/'publish.index';assert not alternate.exists()
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate))
    git('read-tree',parent,env=env);git('add','--',*names,env=env);tree=git('write-tree',env=env)
    assert set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree,env=env).splitlines())==set(names)
    commit=git('commit-tree',tree,'-p',parent,input='Record deep_c238 official failed improvement and revise submission priority\n\nMatch the actual uploaded ZIP and CSV to the frozen candidate before attributing the user-reported 96.499 receipt. Document the recommendation gap between archived validation, reconstructed model fitting and inference reproducibility. Retire repeat submission of this identical CSV; preserve the historical T2 best and leave other candidates unscored. No models, raw samples, row predictions or training changes are published.\n')
    git('update-ref',f'refs/heads/{BRANCH}',commit,parent);git('push','origin',f'{BRANCH}:refs/heads/{BRANCH}')
    assert git('ls-remote','--heads','origin',BRANCH).split()[0]==commit
    assert git('rev-parse','HEAD')==head and git('branch','--show-current')==branch and git('diff','--name-status')==dirty and git('diff','--cached','--name-status')==staged and sha(real)==before
    record={'branch':BRANCH,'commit':commit,'remote_verified':True,'other_worktree_changes_preserved':True}
    (ROOT/'GITHUB_RECORD.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');print(json.dumps(record))

if __name__=='__main__':main()
