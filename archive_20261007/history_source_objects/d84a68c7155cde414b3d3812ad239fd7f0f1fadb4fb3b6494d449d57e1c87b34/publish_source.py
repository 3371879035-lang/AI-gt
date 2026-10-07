"""Explicit source-only backup through an isolated bare repository and index.

No root checkout/branch/index mutation, no recursive workspace staging, no force
push. Prepare fixes the exact whitelist before a single authorized publication.
"""
import argparse,hashlib,json,os,re,shutil,subprocess,time
from pathlib import Path
ROOT=Path('D:/AI+钢铁')
TASK=ROOT/'research/overnight_breakthrough_20261003'
PUB=TASK/'publication'
REMOTE='https://github.com/3371879035-lang/AI-gt.git'
BRANCH='codex/overnight-deep-20261003'
PARENT_BRANCH='codex/bold-search-20261002'
PREFIX='research/overnight_breakthrough_20261003/'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def git(args,bare=False,index=False,input=None,check=True):
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    if index:env['GIT_INDEX_FILE']=str(PUB/'git.index')
    cmd=['git']+(['--git-dir',str(PUB/'source.git')] if bare else [])+list(args)
    r=subprocess.run(cmd,cwd=ROOT,env=env,input=input,capture_output=True,text=True,encoding='utf-8',errors='replace')
    if check and r.returncode:raise RuntimeError('Git command failed '+repr(args[:3])+': '+r.stderr[-4000:])
    return r
def root_state():
    gd=Path(git(['rev-parse','--absolute-git-dir']).stdout.strip())
    names=set(git(['diff','--name-only']).stdout.splitlines())|set(git(['diff','--cached','--name-only']).stdout.splitlines())
    return dict(head=git(['rev-parse','HEAD']).stdout.strip(),symbolic_head=git(['symbolic-ref','HEAD']).stdout.strip(),
        index_sha256=sha(gd/'index'),tracked_dirty={n:sha(ROOT/n) if (ROOT/n).is_file() else None for n in sorted(names)})
def require(value,reason):
    if not value:raise ValueError(reason)
def prepare():
    require(not (PUB/'MANIFEST.json').exists(),'Whitelist already fixed; inspect it rather than overwrite')
    session=read(TASK/'deep_transformer/SESSION.json');run=read(TASK/'orchestration/deep_run/SESSION.json')
    mappings=[]
    for name,h in session['sources'].items():
        src=Path(session['snapshot'])/name;require(sha(src)==h,'Frozen worker source '+name)
        mappings.append((src,'deep_transformer/'+name))
    for name in ('verification.py','full_export.py','blind_refit_driver.py','test_blind_refit_driver.py','test_deep.py','test_delivery.py','actual_checks.py','prepare.py'):
        mappings.append((TASK/'deep_transformer'/name,'deep_transformer/'+name))
    for name in ('controller.py','policy.py','test_orchestration.py','historical_replay.py','make_run_config.py','prelaunch_repair.py'):
        mappings.append((TASK/'orchestration'/name,'orchestration/'+name))
    require(sha(TASK/'orchestration/controller.py')==run['controller_sha256'],'Actually running controller source')
    require(sha(TASK/'orchestration/policy.py')==run['policy_source_sha256'],'Actually running policy source')
    tests=read(TASK/'deep_transformer/TESTS.json');prefix=read(TASK/'deep_transformer/ACTUAL_PREFIX_GATE.json')
    delivery=read(TASK/'deep_transformer/DELIVERY_READY.json');orchestration=read(TASK/'orchestration/TESTS.json')
    require(tests['passed'] and prefix['passed'] and orchestration['passed'],'Real engineering gates')
    for name,h in delivery['source_hashes'].items():require(sha(TASK/'deep_transformer'/name)==h,'Delivery source identity '+name)
    public=dict(schema='public_source_aggregate_v1',client_date='2026-10-03',
        experiment='CPU continuation of actual V32 column context',
        registered_jobs=18,mechanisms=['row_only','induced_column','query_scaling_pc'],origins=['Time residual','independent dual raw22'],
        cold_observation_grace_steps=8192,maximum_steps=32768,post_grace_plateau_patience=4,
        fixed_seed=20261002,lr=0.001,context_size=96,query_batch=32,one_thread_per_worker=True,
        worker_resume_checks=dict(passed=tests['tests'],scope='exact network/AdamW/NumPy+Torch RNG continuation, fixed/query isolation and saved inference'),
        actual_prefix_controls=[{k:r[k] for k in ('config','fold','steps','curves_events_prediction_ID_exact','seconds')} for r in prefix['records']],
        controller_engineering_checks=orchestration['tests_run'],delivery_engineering_checks=delivery['engineering_tests']['passed'],
        stage='actual deep CPU study launched; this backup does not assert finished models, confirmed score gain or submission readiness',
        full_export_interface_ready=True,full_export_model_training_claimed=False,
        blind_refit_dispatcher_engineering_checks=3,blind_refit_or_full_fit_launched_by_backup=False,
        official_new_score=None,development_folds_reused=True,original_confirmation_used=False,
        no_complete_DreamRSI_or_RRSI_claim=True,no_full_TabPFN_claim=True,
        GPU_used=False,paid_services=False,external_weights=False,competition_uploaded=False,
        public_content='source and scalar engineering aggregates only; private data/model/prediction artifacts excluded')
    generated=PUB/'generated';generated.mkdir(parents=True,exist_ok=True)
    write(generated/'PUBLIC_VALIDATION.json',public)
    method=read(TASK/'orchestration/METHOD_BOUNDARIES.json')
    method['status']='actual source-gated CPU controller launched; finite local adaptation, not complete paper replication'
    write(generated/'PUBLIC_METHOD_BOUNDARIES.json',method)
    reproduction='''CPU deepening source backup, 2026-10-03 (Asia/Shanghai)

This commit contains implementation and aggregate engineering evidence only.
It contains no official data, labels, row IDs, private fitted parameters,
teacher weights, FIT memory, predictions, per-row losses, CSV or ZIP submissions.
Code backup does not mean a new score gain or an accepted competition candidate.

The actual V32 architecture, learning rate, initial seed, dimensions, labelled
support96/query32 episodes and MAE are held fixed. Existing-direction deepening
uses a minimum 8192 updates and maximum 32768, with model/AdamW/NumPy+Torch RNG
continued rather than restarted. Prefix320 matches actual historical controls.

To reproduce locally, obtain the organizer-authorized training/test-feature
files and build the lawful same-FIT parent capsules using the recorded earlier
pipeline. Those private capsules and weights are not distributed in GitHub.
Use D:/python/python.exe -X utf8 -B. No GPU is used in this study.

1. Run deep_transformer/test_deep.py and actual_checks.py against lawful data.
2. Run deep_transformer/prepare.py once to freeze the worker sources and plans.
3. Run orchestration/make_run_config.py and controller.py prepare, then launch
   that single controller.py run driver. Never restart a finished recorded job.
4. verification.py freeze --directory <newdir> freezes actual own-inner config
   and completed selected budget. Queue its blind jobs using snapshot/worker.py.
5. verification.py review performs all blind source/data/output gates before
   an independent metric interpreter opens the reused local outer targets.
   That metric output must not change the frozen budget, mix or controller reward.
6. full_export.py prepare --build <full_builds/name> --source-result <RESULT.json>
   binds an actual completed own-inner source. train performs fixed full FIT;
   verify launches two independent offline inference processes and checks CSV/ZIP.

Cold raw22 direct ignores two NaN parent slots and needs no T2 teacher weights.
Time residual full FIT uses lawful row-excluded OOF teachers fit on1836 rows;
test inference executes an audited frozen full2754-row teacher. This teacher-size
change is explicitly recorded. FIT labelled support memory is a private model
deployment dependency, not an externally pretrained model.

Dream-RSI/RRSI adaptation is bounded: actual historical feedback and executable
resource actions, exact restoration, own-fold Bayesian ordering, conditional
paired row resampling and plateau/deepening requests. It is not a complete paper
implementation, arbitrary source self-research, RL or calibrated training noise.
There are no external pretrained weights, hidden-label estimates or automatic
competition submissions. Histories and development views remain correlated/reused.
'''
    (generated/'PUBLIC_REPRODUCTION.txt').write_text(reproduction,encoding='utf-8')
    for name in ('PUBLIC_VALIDATION.json','PUBLIC_METHOD_BOUNDARIES.json','PUBLIC_REPRODUCTION.txt'):
        mappings.append((generated/name,name))
    mappings.append((Path(__file__),'publication/publish_source.py'))
    entries=[];stage=PUB/'staged'
    for source,relative in mappings:
        target=PREFIX+relative
        require(source.suffix in ('.py','.json','.txt'),'Unexpected public format')
        require(source.stat().st_size<=80000,'Source/aggregate too large for narrow public backup')
        payload=source.read_text(encoding='utf-8-sig')
        require(not re.search(r'ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,}|-----BEGIN (?:RSA|OPENSSH) PRIVATE KEY-----',payload),'Credential-like material')
        dest=stage/target;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        entries.append(dict(repo_path=target,sha256=sha(dest),bytes=dest.stat().st_size,kind='source' if source.suffix=='.py' else 'scalar_aggregate_or_reproduction'))
    manifest=dict(schema='fixed_explicit_public_whitelist_v1',created_epoch=time.time(),branch=BRANCH,parent_branch=PARENT_BRANCH,
        files=entries,all_additions_under_task_prefix=True,scope='source and small engineering aggregates only',
        excluded=['data','labels','per-row arrays','private fitted tensors','FIT memory','models','checkpoint','predictions','CSV','ZIP','runtime STATE/SESSION','unimplemented history mechanisms'],
        force_push=False,root_index_or_worktree_staging=False)
    write(PUB/'MANIFEST.json',manifest)
    write(stage/(PREFIX+'CODE_PUBLIC_MANIFEST.json'),manifest)
    write(PUB/'ROOT_STATE_BEFORE.json',root_state())
    print(json.dumps(dict(state='public_whitelist_fixed_not_pushed',files=len(entries)+1,manifest=str(PUB/'MANIFEST.json')),ensure_ascii=False))
def refs():
    r=git(['ls-remote','--heads',REMOTE,'refs/heads/'+BRANCH,'refs/heads/'+PARENT_BRANCH])
    return {line.split()[1]:line.split()[0] for line in r.stdout.splitlines() if line.strip()}
def publish():
    require(not (PUB/'REMOTE_RECORD.json').exists(),'Already published/recorded; inspect evidence instead')
    manifest=read(PUB/'MANIFEST.json');entries=manifest['files'];public_manifest=PREFIX+'CODE_PUBLIC_MANIFEST.json'
    for e in entries:require(sha(PUB/'staged'/e['repo_path'])==e['sha256'],'Fixed whitelist payload changed')
    expected={e['repo_path'] for e in entries}|{public_manifest}
    # All Git object/index writes go to this isolated bare store, never ROOT/.git.
    git(['init','--bare',str(PUB/'source.git')]);git(['remote','add','origin',REMOTE],bare=True)
    user=git(['config','user.name']).stdout.strip();email=git(['config','user.email']).stdout.strip()
    require(user and email,'Existing repository commit identity is required')
    git(['config','user.name',user],bare=True);git(['config','user.email',email],bare=True)
    message=PUB/'COMMIT_MESSAGE.txt';message.write_text('Add CPU deepening and source-bound export pipeline\n\nPreserve exact V32 continuation and source/data/role gates; publish only code and aggregate engineering evidence. Private model/data/prediction artifacts are excluded.\n',encoding='utf-8')
    record=None
    for attempt in range(3):
        current=refs();branch_ref='refs/heads/'+BRANCH;parent_ref='refs/heads/'+PARENT_BRANCH
        base=current.get(branch_ref,current.get(parent_ref));require(base,'No actual remote base branch')
        chosen=branch_ref if branch_ref in current else parent_ref
        git(['fetch','--depth=1','origin',chosen],bare=True)
        fetched=git(['rev-parse','FETCH_HEAD'],bare=True).stdout.strip()
        if fetched!=base:continue
        git(['read-tree',base],bare=True,index=True)
        for path in sorted(expected):
            blob=git(['hash-object','-w',str(PUB/'staged'/path)],bare=True).stdout.strip()
            git(['update-index','--add','--cacheinfo','100644,'+blob+','+path],bare=True,index=True)
        tree=git(['write-tree'],bare=True,index=True).stdout.strip()
        commit=git(['commit-tree',tree,'-p',base,'-F',str(message)],bare=True).stdout.strip()
        changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',base,commit],bare=True).stdout.splitlines())
        require(changed<=expected and changed,'Unexpected tree changes')
        for name in changed:require(name.startswith(PREFIX),'Task prefix escape')
        now=refs()
        if now.get(chosen)!=base or (branch_ref not in current and branch_ref in now):continue
        # A normal push rejects a competing branch advance; never force or lease.
        pushed=git(['push','origin',commit+':'+branch_ref],bare=True,check=False)
        if pushed.returncode:
            write(PUB/('PUSH_ATTEMPT_'+str(attempt)+'.json'),dict(base=base,commit=commit,returncode=pushed.returncode,stderr=pushed.stderr[-4000:]))
            continue
        remote=refs().get(branch_ref);require(remote==commit,'Remote verification mismatch')
        after=root_state();before=read(PUB/'ROOT_STATE_BEFORE.json')
        require(after==before,'Root HEAD/index/tracked dirty files changed; inspect concurrently before any claim')
        record=dict(remote_verified=True,remote=REMOTE,branch=BRANCH,commit=commit,parent=base,parent_ref=chosen,
            committed_paths=sorted(changed),white_manifest_sha256=sha(PUB/'MANIFEST.json'),
            git_tree_sha=tree,root_head_index_tracked_dirty_preserved=True,force_push=False,PR_created=False,
            publication_scope='source and aggregate engineering evidence only',published_epoch=time.time(),
            links=dict(branch='https://github.com/3371879035-lang/AI-gt/tree/'+BRANCH,
                manifest='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+public_manifest,
                worker='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+PREFIX+'deep_transformer/worker.py',
                model='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+PREFIX+'deep_transformer/deep_model.py',
                controller='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+PREFIX+'orchestration/controller.py',
                exporter='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+PREFIX+'deep_transformer/full_export.py'))
        write(PUB/'ROOT_STATE_AFTER.json',after);write(PUB/'REMOTE_RECORD.json',record);break
    require(record,'Publication did not complete within bounded actual remote retries')
    print(json.dumps(dict(remote_verified=True,branch=record['branch'],commit=record['commit'],parent=record['parent'],files=len(record['committed_paths'])),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','publish']);a=p.parse_args();globals()[a.command]()
