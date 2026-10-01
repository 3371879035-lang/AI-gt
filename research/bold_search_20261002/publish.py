"""Publish task-owned source and aggregate evidence with an isolated Git index."""
from pathlib import Path
import os
import subprocess
import tempfile
from common import ROOT,read,write,sha
REPO=ROOT.parents[1]
BRANCH='codex/bold-search-20261002'
BASE='codex/aggressive-origin-20261002'
AGG={'GRAMMAR.json','SETTINGS.json','TESTS.json','SESSION.json','OUTER_FREEZE.json',
     'OUTER_REVIEW.json','REPORT.json','reviewed_jobs.json','FEEDBACK_REVIEW.json',
     'REPRESENTATIVE_CURVES_REVIEW.json','POLICY_REPLAY.json','T2_BASE_AUDIT.json','V4_PREPARE_SCHEMA_REPAIR.json'}


def git(*args,env=None,body=None):
    result=subprocess.run(['git',*args],cwd=REPO,env=env,input=body,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8',errors='replace'))
    return result.stdout.decode('utf-8').strip()


def main():
    existing=git('ls-remote','--heads','origin','refs/heads/'+BRANCH)
    parent=existing.split()[0] if existing else git('ls-remote','--heads','origin','refs/heads/'+BASE).split()[0]
    git('cat-file','-e',parent+'^{commit}')
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list((ROOT/'snapshot').glob('*.py'))
    paths += [ROOT/name for name in AGG if (ROOT/name).exists()]
    paths += [ROOT/'SUPERVISOR.txt']
    paths += list((ROOT/'policy').glob('*.json'))
    for directory in ('grownet_v2','crossfit_metric_v2','structured_fields_v3','anova_kernel_v3','tangent_function_v3','t2_residual_v4'):
        folder=ROOT/directory
        paths += list(folder.glob('*.py'))+list(folder.glob('*.md'))
    names=sorted({path.relative_to(REPO).as_posix() for path in paths})
    if any('/data/' in name or '/results/' in name or name.endswith(('.pkl','.npz','.csv','.zip','.pt')) for name in names):
        raise ValueError('Private training/model artifacts in publication scope')
    head=git('rev-parse','HEAD');dirty=git('status','--porcelain','-uno')
    index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=REPO/index
    original_hash=sha(index)
    fd,temp=tempfile.mkstemp(prefix='bold-source-index-',dir=ROOT);os.close(fd);Path(temp).unlink()
    spec=Path(temp+'.paths');env=dict(os.environ,GIT_INDEX_FILE=temp,GIT_LITERAL_PATHSPECS='1')
    try:
        git('read-tree',parent,env=env)
        spec.write_bytes(b'\0'.join(name.encode('utf-8') for name in names)+b'\0')
        git('add','--pathspec-from-file='+str(spec),'--pathspec-file-nul',env=env)
        tree=git('write-tree',env=env)
        changes=set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree).splitlines())
        if not changes:
            print('No new scoped source/aggregate changes');return
        if not changes<=set(names):raise ValueError('Unexpected commit changes')
        finished=(ROOT/'REPORT.json').exists()
        message=('Record three from-scratch structural research lines for October 2\n\n'
                 'Add shared-member TabM-inspired learning, gradient-metric RFM, and robust joint functional kernels. '
                 'Freeze own-fold feedback choices before blind outer refits, preserve exact historical Gaussian controls, '
                 'and leave CPU/RAM headroom for other AI workloads. Scope: code and aggregate evidence only. '
                 +('Finite first phase completed; local diagnostics are not official results.\n' if finished else 'First phase is running; no result or candidate completion is claimed.\n'))
        commit=git('commit-tree',tree,'-p',parent,body=message.encode('utf-8'))
        git('push','origin',commit+':refs/heads/'+BRANCH)
        if git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]!=commit:
            raise RuntimeError('Remote verification failed')
        ref='refs/heads/'+BRANCH
        old=git('rev-parse',ref) if existing else '0'*40
        git('update-ref',ref,commit,old)
        if git('rev-parse','HEAD')!=head or sha(index)!=original_hash or git('status','--porcelain','-uno')!=dirty:
            raise RuntimeError('Main checkout changed; inspect without restoring')
        record=dict(branch=BRANCH,parent=parent,commit=commit,remote_verified=True,
                    main_HEAD_index_tracked_dirt_preserved=True,published_files=names,
                    phase_completed=finished,source_and_aggregate_only=True)
        write(ROOT/'GITHUB_RECORD.json',record)
        print(commit)
    finally:
        Path(temp).unlink(missing_ok=True);spec.unlink(missing_ok=True)


if __name__=='__main__':main()
