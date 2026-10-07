"""Publish only this task's source and compact evidence using a separate Git index."""
from pathlib import Path
import subprocess, json, os, hashlib

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
BRANCH='codex/five-candidates-20260930'
def git(*args,env=None,input=None):
    return subprocess.run(['git',*args],cwd=REPO,env=env,input=input,text=True,encoding='utf-8',capture_output=True,check=True).stdout.strip()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    old_head=git('rev-parse','HEAD');old_branch=git('branch','--show-current')
    assert old_head=='64284d467b68d701260e6de349a4193bfff2056b'
    tracked=git('diff','--name-status');staged=git('diff','--cached','--name-status')
    index_path=Path(git('rev-parse','--git-path','index'))
    if not index_path.is_absolute():index_path=REPO/index_path
    original_index_hash=sha(index_path)
    files=[]
    for p in ROOT.iterdir():
        if p.suffix in ('.py','.json') and p.name not in ('GITHUB_RECORD.json',):files.append(p)
    files.extend((ROOT/'source').glob('*.py'))
    files.extend((ROOT/'jobs').glob('*.json'))
    files.extend((ROOT/'fit_reports').glob('*.json'))
    files.extend((ROOT/'inference_source').rglob('*'))
    files=[p for p in files if p.is_file()]
    assert all(p.suffix in ('.py','.json','.txt') for p in files)
    rel=[p.relative_to(REPO).as_posix() for p in files]
    alternate=ROOT/'git_publish.index'
    # The fresh path is inside this task, never the real repository index.
    assert not alternate.exists()
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate))
    git('read-tree',old_head,env=env)
    git('add','--',*rel,env=env)
    tree=git('write-tree',env=env)
    expected=set(rel)
    changes=set(git('diff-tree','--no-commit-id','--name-only','-r',old_head,tree,env=env).splitlines())
    assert changes==expected
    commit=git('commit-tree',tree,'-p',old_head,input='Audit DeepSeek history and freeze five model-based risk candidates\n\nRecompute archived world comparisons against the actual local T2 parent; document reused confirmation subsets and units. Export real parameters from 25 isolated refits, retain training-only calibration, and verify five CSVs through an independent offline inference kit. No new official scores or new independent CV scores are claimed. Raw datasets, prediction arrays, model weights and result packages remain local.\n')
    git('update-ref',f'refs/heads/{BRANCH}',commit,'0'*40)
    git('push','origin',f'{BRANCH}:refs/heads/{BRANCH}')
    assert git('rev-parse','HEAD')==old_head and git('branch','--show-current')==old_branch
    assert git('diff','--name-status')==tracked and git('diff','--cached','--name-status')==staged
    assert sha(index_path)==original_index_hash
    remote=git('ls-remote','--heads','origin',BRANCH).split()[0]
    assert remote==commit
    record={'branch':BRANCH,'commit':commit,'remote_verified':True,'published_files':len(files),'root_branch_and_index_unchanged':True,'raw_data_models_predictions_not_published':True}
    (ROOT/'GITHUB_RECORD.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record))

if __name__=='__main__':main()
