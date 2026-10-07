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
    for name in ('SUPERVISOR.txt','DESIGN_NOTE.txt','README.txt','SETTINGS.json','BASELINE_IDENTITY.json','FIRST_BATCH_REVIEW.json','LOCAL_SUMMARY.json','deployed_policy.json','exploration_feedback.json','C012_REVIEW.json','C003_FACTOR_REVIEW.json','TEACHER_ENERGY_NOTE.txt','TEACHER_ENERGY_INTEGRATION.json','C004_TEACHER_REVIEW.json','NEW_STRUCTURES_CHECK.json','C005_STRUCTURES_REVIEW.json','FROZEN_PHYSICAL_CHECK.json','FINAL_REPORT_20261001.md','FINAL_STATE_20261001.json','SOURCE_AND_EVIDENCE_MANIFEST.json','CLOSED.json'):
        if (ROOT/name).exists():files.append(ROOT/name)
    names=sorted(set(p.relative_to(REPO).as_posix() for p in files))
    if any('/data/' in n or '/artifacts/' in n or '/cache/' in n or n.endswith(('.npz','.pt','.zip','.csv')) for n in names):raise ValueError('Raw data or learned artefact selected for publication')
    alternate=ROOT/'publish_source.index'
    if alternate.exists():raise RuntimeError('Previous publication index requires inspection')
    env=dict(os.environ,GIT_INDEX_FILE=str(alternate));git('read-tree',parent,env=env);git('add','--',*names,env=env);tree=git('write-tree',env=env)
    changes=set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree,env=env).splitlines())
    if not changes<=set(names):raise ValueError('Publication includes unrelated changes')
    if not changes:raise RuntimeError('No source/evidence changes to publish')
    message='Close interrupted overnight research with verified local evidence\n\nPreserve 24 completed model configurations and three fold-local W07b baselines. Shared-input Attention energy improves on its mechanism precursor but remains below matching T2; no new candidate is promoted. Four restricted-adaptation configurations are implemented and tested but were never queued or trained after supervision interruption. Record automatic deadline exit and paused automation. Publish owned source and aggregate evidence only, preserving the main checkout and index.\n'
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
