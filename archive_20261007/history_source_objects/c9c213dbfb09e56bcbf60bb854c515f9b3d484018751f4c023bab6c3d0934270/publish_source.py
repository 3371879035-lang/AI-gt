"""Publish this task's code and coarse evidence through an isolated Git index."""
import json,os,subprocess,tempfile
from pathlib import Path
from evidence import ROOT,read,write,sha
REPO=ROOT.parent.parent
BRANCH='codex/full-export-top5-20261001'
BASE_BRANCH='codex/tabular-context-evening-20261001'
AGGREGATES=['FROZEN_RECIPES.json','SOURCE_PROVENANCE.json','PREFLIGHT.json','TRAINING_DATA_ISOLATION.json','FULL_TRAINING_ENGINEERING_TESTS.json',
    'TEACHERS_BATCH_COMPLETED.json','HEADS_BATCH_COMPLETED.json','SERIALIZATION_VERIFIER_REPAIR.json','BLAS_INFERENCE_REPAIR.json','DELIVERY_VERIFICATION.json','FINAL_REPORT.txt']
FORBIDDEN={'fit_ids','query_ids','aug_ids','sample_id','sample_ids','fit_indices','query_indices','fit_x','fit_y','query_x','query_y','aug_x','aug_y','targets','labels','prediction_values'}
def git(*args,env=None):
    p=subprocess.run(['git',*args],cwd=REPO,env=env,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout.strip()
def check(v):
    if isinstance(v,dict):
        if set(v)&FORBIDDEN:raise ValueError('Row-level content forbidden in publication')
        for a in v.values():check(a)
    elif isinstance(v,list):
        for a in v:check(a)
def run():
    if not (ROOT/'DELIVERY_VERIFICATION.json').exists():raise ValueError('Five verified exports required before publication')
    if (ROOT/'GITHUB_EXPORT_RECORD.json').exists():raise FileExistsError('Publication already recorded')
    names=[p for p in ROOT.glob('*.py')]+[ROOT/n for n in AGGREGATES]
    names += [p for p in (ROOT/'source').rglob('*') if p.is_file() and p.suffix in ('.py','.json')]
    for p in names:
        if not p.is_relative_to(ROOT) or p.is_symlink():raise ValueError('Unscoped source')
        if p.suffix=='.json':check(read(p))
    head=git('rev-parse','HEAD');index=Path(git('rev-parse','--git-path','index'));index=index if index.is_absolute() else REPO/index
    ih=sha(index);dirty=git('status','--porcelain','-uno');staged=git('diff','--cached','--name-only')
    remote=git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()
    if remote:raise RuntimeError('Export branch already exists; inspect rather than overwrite')
    parent=git('ls-remote','--heads','origin','refs/heads/'+BASE_BRANCH).split()[0]
    git('cat-file','-e',parent+'^{commit}')
    files=sorted(p.relative_to(REPO).as_posix() for p in names)
    write(ROOT/'PUBLICATION_PLAN.json',dict(branch=BRANCH,parent=parent,files=files,source_and_aggregate_only=True,data_models_predictions_excluded=True))
    files.append((ROOT/'PUBLICATION_PLAN.json').relative_to(REPO).as_posix())
    fd,tmp=tempfile.mkstemp(prefix='own-export-index-',dir=ROOT);os.close(fd);Path(tmp).unlink();env=dict(os.environ,GIT_INDEX_FILE=tmp,GIT_LITERAL_PATHSPECS='1')
    spec=Path(tmp+'-paths')
    try:
        git('read-tree',parent,env=env);spec.write_bytes(b'\0'.join(n.encode('utf-8') for n in files)+b'\0')
        git('add','--pathspec-from-file='+str(spec),'--pathspec-file-nul',env=env);tree=git('write-tree',env=env)
        body=ROOT/'PUBLICATION_MESSAGE.txt';body.write_text('Complete five experimental full-data training and round2 export pipelines\n\nRecord 20 official-only cold T2 teachers, physically excluded nested queries, fixed full-refit recipes, bounded context geometry, 12 neural updates/refits and 3 frozen parent fallback members. Verify five distinct 322-row result-only ZIPs and byte-identical fresh-process CSV inference. Publish code and aggregate evidence only; no row data, labels, model weights or prediction files. New exports have no official score or independent generalization claim.\n',encoding='utf-8')
        commit=git('commit-tree',tree,'-p',parent,'-F',str(body),env=env);git('update-ref','refs/heads/'+BRANCH,commit,'0'*40)
        git('push','origin',commit+':refs/heads/'+BRANCH)
        if git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]!=commit:raise RuntimeError('Push not verified')
        if git('rev-parse','HEAD')!=head or sha(index)!=ih or git('status','--porcelain','-uno')!=dirty or git('diff','--cached','--name-only')!=staged:raise RuntimeError('Main state changed; inspect without restoring')
        write(ROOT/'GITHUB_EXPORT_RECORD.json',dict(branch=BRANCH,commit=commit,parent=parent,remote_verified=True,main_HEAD_index_tracked_dirt_preserved=True,source_and_aggregate_only=True,files=len(files)))
        print(json.dumps(read(ROOT/'GITHUB_EXPORT_RECORD.json'),ensure_ascii=False),flush=True)
    finally:Path(tmp).unlink(missing_ok=True);spec.unlink(missing_ok=True)
if __name__=='__main__':run()
