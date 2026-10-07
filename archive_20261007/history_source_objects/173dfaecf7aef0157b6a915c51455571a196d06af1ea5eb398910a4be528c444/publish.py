"""Publish scoped source and aggregate evidence with an isolated Git index."""
import os,json,subprocess,tempfile
from pathlib import Path
from common import ROOT,sha,read,write
REPO=ROOT.parent.parent
BRANCH='codex/aggressive-origin-20261002'
BASE='codex/full-export-top5-20261001'
AGG={'TESTS.json','SESSION.json','OFFICIAL_RECEIPT.json','POLICY_UPDATE.json','POLICY_REPLAY.json','INNER_REVIEW.json','OUTER_FREEZE.json','OUTER_REVIEW.json','REPORT.json','WAVE1_COMPLETED.json','WAVE2_COMPLETED.json','FINAL_REVIEW.json','PUBLICATION_PLAN.json','CONTROLS_FREEZE.json','ACTUAL_KERNEL_PARENT_REVIEW.json','NOVELTY_PROPOSAL.json','NOVELTY_FREEZE.json','NOVELTY_REVIEW.json'}
FORBIDDEN={'fit_ids','query_ids','fit_idx','eval_idx','sample_id','fit_x','fit_y','query_x','query_y','selection_y','prediction_values','labels','targets'}
def git(*args,env=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()
def check(d):
    if isinstance(d,dict):
        if set(d)&FORBIDDEN:raise ValueError('Forbidden row-level metadata')
        for v in d.values():check(v)
    elif isinstance(d,list):
        for v in d:check(v)
def run():
    if not (ROOT/'FINAL_REVIEW.json').exists():raise ValueError('Read results and write final review first')
    if (ROOT/'GITHUB_RECORD.json').exists():raise FileExistsError('Publication already completed')
    candidates=[]
    stages=[ROOT,ROOT/'functional_v2',ROOT/'symbolic_v3',ROOT/'kernel_v4',ROOT/'joint_kernel_v5']
    for stage in stages:
        candidates.extend(stage.glob('*.py'));candidates.extend(stage.glob('*.md'))
        if (stage/'snapshot').exists():candidates.extend((stage/'snapshot').glob('*.py'))
        candidates.extend(p for p in stage.glob('*.json') if p.name in AGG)
    delivery=ROOT/'delivery/JointKernel_FullReplacement'
    if delivery.exists():
        candidates.extend(delivery.glob('*.md'))
        for n in ['FROZEN_RECIPE.json','TRAIN_FULL.json','DELIVERY_VERIFICATION.json','PORTABLE_COLD_RETRAIN.json']:
            p=delivery/'models'/n
            if p.exists():candidates.append(p)
    for p in candidates:
        if p.is_symlink() or not p.is_relative_to(ROOT):raise ValueError('Unscoped publication')
        if p.suffix=='.json':check(read(p))
    index=Path(git('rev-parse','--git-path','index'));index=index if index.is_absolute() else REPO/index
    main=git('rev-parse','HEAD');index_sha=sha(index);dirty=git('status','--porcelain','-uno');staged=git('diff','--cached','--name-only')
    if git('ls-remote','--heads','origin','refs/heads/'+BRANCH):raise RuntimeError('Branch exists; inspect before appending')
    parent=git('ls-remote','--heads','origin','refs/heads/'+BASE).split()[0];git('cat-file','-e',parent+'^{commit}')
    files=sorted(set(p.relative_to(REPO).as_posix() for p in candidates))
    write(ROOT/'PUBLICATION_PLAN.json',dict(branch=BRANCH,parent=parent,files=files,scope='Source and aggregate evidence only; no training rows, models or CSV predictions'))
    files.append((ROOT/'PUBLICATION_PLAN.json').relative_to(REPO).as_posix())
    fd,tmp=tempfile.mkstemp(prefix='aggressive-source-index-',dir=ROOT);os.close(fd);Path(tmp).unlink();spec=Path(tmp+'-paths');env=dict(os.environ,GIT_INDEX_FILE=tmp,GIT_LITERAL_PATHSPECS='1')
    try:
        git('read-tree',parent,env=env);spec.write_bytes(b'\0'.join(f.encode('utf-8') for f in files)+b'\0')
        git('add','--pathspec-from-file='+str(spec),'--pathspec-file-nul',env=env);tree=git('write-tree',env=env)
        body=ROOT/'COMMIT_MESSAGE.txt';body.write_text('Explore aggressive independent two-target structural origins\n\nRecord direct high-order/Attention tensor, conditional density, positive functional/crossfit coupling, FIT-grown symbolic coordinates, and evidence-trained functional kernel priors. Preserve actual C06396.5134 receipt separately from local canonical T2 controls. Publish actual negative results and protocol limitations, not unscored champions. Record per-fold inner-feedback allocation and blind worker/refit boundaries. Source and aggregate evidence only; official rows, fitted models, and predictions are excluded.\n',encoding='utf-8')
        commit=git('commit-tree',tree,'-p',parent,'-F',str(body),env=env);git('update-ref','refs/heads/'+BRANCH,commit,'0'*40);git('push','origin',commit+':refs/heads/'+BRANCH)
        if git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]!=commit:raise RuntimeError('Remote not verified')
        if git('rev-parse','HEAD')!=main or sha(index)!=index_sha or git('status','--porcelain','-uno')!=dirty or git('diff','--cached','--name-only')!=staged:raise RuntimeError('Main changed: inspect without restoring')
        write(ROOT/'GITHUB_RECORD.json',dict(branch=BRANCH,commit=commit,parent=parent,remote_verified=True,source_and_aggregate_only=True,main_HEAD_index_tracked_dirt_preserved=True,files=len(files)))
        print(json.dumps(read(ROOT/'GITHUB_RECORD.json'),ensure_ascii=False))
    finally:Path(tmp).unlink(missing_ok=True);spec.unlink(missing_ok=True)
if __name__=='__main__':run()
