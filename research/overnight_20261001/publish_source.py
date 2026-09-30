"""Publish only owned source and aggregate evidence, preserving the checkout."""
from pathlib import Path
import hashlib,json,os,subprocess
from runner import ROOT,save,sha
REPO=ROOT.parents[1]
BRANCH='codex/overnight-20261001'
def git(*args,env=None,input=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,input=input,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()
def publish():
    head=git('rev-parse','HEAD');branch=git('branch','--show-current');dirty=git('diff','--name-status');staged=git('diff','--cached','--name-status')
    index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=REPO/index
    ih=sha(index)
    remote=git('ls-remote','--heads','origin',BRANCH)
    if remote:
        parent=remote.split()[0]
        local=git('rev-parse',f'refs/heads/{BRANCH}')
        if local!=parent:raise RuntimeError('Remote/local research branch diverged; do not overwrite')
    else:parent=git('rev-parse','refs/heads/codex/five-candidates-20260930')
    files=list(ROOT.glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'proposals').glob('*.json'))
    for name in ('SUPERVISOR.txt','DESIGN_NOTE.txt','README.txt','SETTINGS.json','BASELINE_IDENTITY.json','FIRST_BATCH_REVIEW.json','LOCAL_SUMMARY.json','deployed_policy.json','exploration_feedback.json','C012_REVIEW.json','C003_FACTOR_REVIEW.json','TEACHER_ENERGY_NOTE.txt','TEACHER_ENERGY_INTEGRATION.json'):
        if (ROOT/name).exists():files.append(ROOT/name)
    names=sorted(set(p.relative_to(REPO).as_posix() for p in files))
    if any('/data/' in n or '/artifacts/' in n or '/cache/' in n or n.endswith(('.npz','.pt','.zip','.csv')) for n in names):raise ValueError('Raw data or learned artefact selected for publication')
    alternate=ROOT/'publish_source.index'
    if alternate.exists():raise RuntimeError('Previous publication index requires inspection')
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate));git('read-tree',parent,env=env);git('add','--',*names,env=env);tree=git('write-tree',env=env)
    changes=set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree,env=env).splitlines())
    if not changes<=set(names):raise ValueError('Publication includes unrelated changes')
    if not changes:raise RuntimeError('No source/evidence changes to publish')
    message='Advance bounded structural research from target geometry to teacher-supervised joint energy\n\nRetain the actual negative twelve-recipe local evidence and matched T2/W07b benchmarks. Add teacher-centered energy-force supervision, independent and Attention controls, freeze all training phases, and preserve same-checkpoint inference-step diagnostics. Publish source and aggregate evidence only, without raw data, labels, weights or row predictions. Authorized stop remains October 1 10:00 Beijing.\n'
    commit=git('commit-tree',tree,'-p',parent,input=message)
    if remote:git('update-ref',f'refs/heads/{BRANCH}',commit,parent)
    else:git('update-ref',f'refs/heads/{BRANCH}',commit,'0'*40)
    git('push','origin',f'{BRANCH}:refs/heads/{BRANCH}')
    if git('ls-remote','--heads','origin',BRANCH).split()[0]!=commit:raise RuntimeError('Remote verification failed')
    if git('rev-parse','HEAD')!=head or git('branch','--show-current')!=branch or git('diff','--name-status')!=dirty or git('diff','--cached','--name-status')!=staged or sha(index)!=ih:raise RuntimeError('Checkout/index was unexpectedly changed')
    save(ROOT/'GITHUB_RECORD.json',{'branch':BRANCH,'commit':commit,'remote_verified':True,'checkout_and_index_preserved':True,'published_files':names,'raw_data_weights_row_predictions_not_published':True})
    alternate.unlink()
    print(json.dumps({'branch':BRANCH,'commit':commit,'remote_verified':True,'files':len(names)},ensure_ascii=False))
if __name__=='__main__':publish()
