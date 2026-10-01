"""Publish own source and aggregate evidence with an isolated Git index.

No model/data/row output is selected. Main HEAD, index, staged files and tracked
dirty files must remain unchanged. Plan is read-only with respect to Git; run
is permitted only after the authorized research deadline and local closeout.
"""
import argparse,hashlib,json,os,subprocess,tempfile
from datetime import datetime
from pathlib import Path
from common import ROOT,read,write,sha

REPO=ROOT.parents[1]
PARENT='3f34ac4708355fb8f5bbb86bb3357fcd56a837d1'
BRANCH='codex/t2-reliability-context-20261001'
ROW_KEYS={'fit_ids','query_ids','aug_ids','sample_ids','sample_id','fit_idx','valid_idx','query_idx','train_idx','fit_x','fit_y','query_x','query_y','aug_x','aug_y','truth','targets','labels','parent_predictions','prediction_values','answer_values'}

def git(*args,env=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()

def scrub(value):
    if isinstance(value,dict):return {k:scrub(v) for k,v in value.items() if k not in ROW_KEYS and not(k.startswith(('e0_','e1_','e2_')) and k.endswith(('_y','_x','_ids','_parent','_parts')))}
    if isinstance(value,list):return [scrub(v) for v in value]
    return value

def stages():
    result=[ROOT]
    for p in ROOT.iterdir():
        if p.is_dir() and (p/'common.py').exists() and any((p/n).exists() for n in ('controller.py','verify.py','cache.py')):result.append(p)
    return sorted(result)

def collect():
    paths=[];manifest=[]
    for stage in stages():
        py=list(stage.glob('*.py'));paths+=py+list(stage.glob('*.md'))
        for name in ('SETTINGS.json','SUPERVISOR.txt','REPORT.json','REPORT.txt','ENGINEERING_CHECKS.json','READY.json','FAILED.json','FINAL_REPORT.json','FINAL_REPORT.md','STOPPED_AT_DEADLINE.json'):
            if (stage/name).is_file():paths.append(stage/name)
        if stage==ROOT:
            for pattern in ('*PROPOSAL.json','*REVIEW.json','*AUDIT.json','*REPAIR*.json','*CHECKS.json','*REPORT.md','FINAL_REPORT.json','RESEARCH_LEDGER.json'):
                paths+=list(ROOT.glob(pattern))
        for pattern in ('*_TREE.json','*_DECISION.json','*_REPLAY.json','*_DATA_ISOLATION.json'):
            paths+=list((stage/'controllers').glob(pattern))
        records=[scrub(read(p)) for p in (stage/'results').glob('*/RESULT.json')]
        records += [scrub(read(p)) for p in (stage/'teachers').glob('*/RESULT.json')]
        aggregate=stage/'PUBLIC_AGGREGATES.json';write(aggregate,dict(records=records,count=len(records),row_data_excluded=True));paths.append(aggregate)
        session=read(stage/'SESSION.json') if (stage/'SESSION.json').exists() else {}
        public=dict(stage=stage.name,source_hashes=session.get('sources',{}),source_session_sha256=sha(stage/'SESSION.json') if session else None,
            seed=session.get('seed'),folds=[{k:v for k,v in f.items() if k in ('fold','data_sha256','original_inner_data_sha256','source_blind_FIT_sha256','nested_episode_source_sha256','nested_teacher_cache_manifest_sha256','previous_ancestor_manifest_sha256','reference_owner','reference_wmape')} for f in session.get('folds',[])],
            local_only=True,original_confirmation_not_opened=True,external_weights_or_data_used=False,official_reward_used=False)
        p=stage/'PUBLIC_SESSION.json';write(p,public);paths.append(p)
        manifest.append(dict(stage=stage.name,source_files=len(py),completed_records=len(records),report_status=read(stage/'REPORT.json').get('status') if(stage/'REPORT.json').exists() else None,
            invalid_implementation_attempt=(stage/'FAILED.json').exists(),source_manifest_sha256=public['source_session_sha256']))
    names=sorted({p.relative_to(REPO).as_posix() for p in paths})
    prefix=ROOT.relative_to(REPO).as_posix()+'/'
    for n in names:
        p=REPO/n
        if not n.startswith(prefix) or p.suffix not in ('.py','.md','.txt','.json') or p.is_symlink():raise ValueError('Unscoped publication path')
        if p.suffix=='.json':
            content=read(p)
            if scrub(content)!=content:raise ValueError('Row fields detected in public allowlist: '+n)
    write(ROOT/'PUBLICATION_PLAN.json',dict(branch=BRANCH,parent=PARENT,stages=manifest,files=names,total_bytes=sum((REPO/n).stat().st_size for n in names),no_row_data_or_models=True))
    names.append((ROOT/'PUBLICATION_PLAN.json').relative_to(REPO).as_posix())
    return names,manifest

def run():
    if datetime.now().astimezone()<datetime.fromisoformat('2026-10-01T20:00:00+08:00'):raise RuntimeError('Do not interrupt research for early publication')
    if not(ROOT/'STOPPED_AT_DEADLINE.json').exists():raise RuntimeError('Own-process closeout not recorded')
    if (ROOT/'GITHUB_RECORD.json').exists():raise FileExistsError('Already published')
    head=git('rev-parse','HEAD');idx=Path(git('rev-parse','--git-path','index'));idx=idx if idx.is_absolute() else REPO/idx
    index_hash=sha(idx);dirt=git('status','--porcelain','-uno');staged=git('diff','--cached','--name-only')
    if git('ls-remote','--heads','origin','refs/heads/'+BRANCH):raise RuntimeError('Remote branch exists; never overwrite')
    names,manifest=collect();fd,tmp=tempfile.mkstemp(prefix='final-own-index-',dir=ROOT);os.close(fd);Path(tmp).unlink();env=os.environ.copy();env['GIT_INDEX_FILE']=tmp
    try:
        git('read-tree',PARENT,env=env)
        spec=Path(tmp+'-paths')
        spec.write_bytes(b'\0'.join(n.encode('utf-8') for n in names)+b'\0')
        try:
            literal_env=dict(env,GIT_LITERAL_PATHSPECS='1')
            git('add','--pathspec-from-file='+str(spec),'--pathspec-file-nul',env=literal_env)
        finally:spec.unlink(missing_ok=True)
        tree=git('write-tree',env=env)
        body=ROOT/'publication-message.txt';body.write_text('Record bounded T2 structural and contextual research\n\nPublish source and aggregate matched local evidence for teacher-size, expert, latent-PC, protected auxiliary gradients, pair reference, nuisance invariance and function-posterior mechanisms. Record failed preparation separately. Preserve official deployment, closed confirmation and unrelated main checkout.\n','utf-8')
        commit=git('commit-tree',tree,'-p',PARENT,'-F',str(body),env=env);git('update-ref','refs/heads/'+BRANCH,commit,'0'*40);git('push','origin',commit+':refs/heads/'+BRANCH)
        if git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]!=commit:raise RuntimeError('Remote SHA mismatch')
        if git('rev-parse','HEAD')!=head or sha(idx)!=index_hash or git('status','--porcelain','-uno')!=dirt or git('diff','--cached','--name-only')!=staged:raise RuntimeError('Main changed; investigate without restoring')
        write(ROOT/'GITHUB_RECORD.json',dict(branch=BRANCH,commit=commit,remote_verified=True,main_head_index_tracked_dirt_preserved=True,source_aggregate_only=True,files=names,stages=manifest))
        print(json.dumps(dict(commit=commit,branch=BRANCH,files=len(names),remote_verified=True),ensure_ascii=False))
    finally:Path(tmp).unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','run']);a=p.parse_args()
    if a.mode=='run':run()
    else:
        names,manifest=collect();print(json.dumps(dict(files=len(names),stages=manifest,git_untouched=True),ensure_ascii=False))
