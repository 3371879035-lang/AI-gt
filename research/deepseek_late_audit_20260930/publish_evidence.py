"""Append this audit to the existing evidence branch without touching the real index."""
from pathlib import Path
import subprocess,os,json,hashlib
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];BRANCH='codex/five-candidates-20260930'
def git(*args,env=None,input=None):return subprocess.run(['git',*args],cwd=REPO,env=env,input=input,text=True,encoding='utf-8',capture_output=True,check=True).stdout.strip()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    head=git('rev-parse','HEAD');branch=git('branch','--show-current');dirty=git('diff','--name-status');staged=git('diff','--cached','--name-status')
    real_index=Path(git('rev-parse','--git-path','index'));real_index=real_index if real_index.is_absolute() else REPO/real_index;before_index=sha(real_index)
    parent=git('rev-parse',f'refs/heads/{BRANCH}')
    assert git('ls-remote','--heads','origin',BRANCH).split()[0]==parent
    selected=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py','.json') and p.name!='GITHUB_RECORD.json']
    selected.append(ROOT/'FINAL_REPORT.txt')
    selected.extend(ROOT/f/'REPORT.json' for f in ('dev0','dev1','dev2'))
    relative=[p.relative_to(REPO).as_posix() for p in selected]
    alternate=ROOT/'git_publish.index';assert not alternate.exists()
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate))
    git('read-tree',parent,env=env);git('add','--',*relative,env=env);tree=git('write-tree',env=env)
    assert set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree,env=env).splitlines())==set(relative)
    commit=git('commit-tree',tree,'-p',parent,input='Validate late Iron extrapolation against the exact fold-local T2 ancestry\n\nConfirm ZIP formulas, model-based Iron provenance and V17 outputs. Identify full-data parent leakage in the original proxy comparisons; independently refit V18E/V19A in all three local development folds with an exact matching T2 Iron baseline. Freeze an updated portfolio with two parameter-based Iron risk candidates, retaining training-only Time calibration. Preserve negative local evidence and claim no new official score or independent holdout. Model weights, raw samples and prediction arrays remain local.\n')
    git('update-ref',f'refs/heads/{BRANCH}',commit,parent);git('push','origin',f'{BRANCH}:refs/heads/{BRANCH}')
    assert git('ls-remote','--heads','origin',BRANCH).split()[0]==commit
    assert git('rev-parse','HEAD')==head and git('branch','--show-current')==branch
    assert git('diff','--name-status')==dirty and git('diff','--cached','--name-status')==staged and sha(real_index)==before_index
    result={'branch':BRANCH,'commit':commit,'source_and_aggregate_evidence_only':True,'files_published':len(selected),'root_checkout_and_index_unchanged':True,'remote_verified':True}
    (ROOT/'GITHUB_RECORD.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
