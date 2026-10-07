"""One bounded source/aggregate append, isolated index, exact-byte blob gate."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,uuid,time

ROOT=Path(r'D:\AI+钢铁')
TASK=ROOT/'research/overnight_breakthrough_20261003'
PUB=Path(__file__).resolve().parent
BARE=PUB.parent/'source.git'
REMOTE='https://github.com/3371879035-lang/AI-gt.git'
REF='refs/heads/codex/overnight-deep-20261003'
PREFIX='research/overnight_breakthrough_20261003/publication/append_rnc_20261003_v1/'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def need(x,m):
    if not x:raise ValueError(m)
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.partial')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(t,p)
def git(args,bare=False,index=False,raw=False):
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    if index:env['GIT_INDEX_FILE']=str(PUB/'isolated.index')
    p=subprocess.run(['git']+(['--git-dir',str(BARE)] if bare else [])+list(args),cwd=ROOT,
        env=env,capture_output=True,text=not raw,encoding=None if raw else 'utf-8',check=True)
    return p.stdout
def remote():
    rows=git(['ls-remote','--heads',REMOTE,REF]).strip().splitlines()
    need(len(rows)==1,'Actual remote ref')
    h,r=rows[0].split();need(r==REF,'Remote branch');return h
def state():
    gd=Path(git(['rev-parse','--absolute-git-dir']).strip())
    names=set(git(['diff','--name-only','-z']).split('\0'))|set(git(['diff','--cached','--name-only','-z']).split('\0'));names.discard('')
    return dict(head=git(['rev-parse','HEAD']).strip(),symbolic_head=git(['symbolic-ref','HEAD']).strip(),
        index_sha256=sha(gd/'index'),tracked_dirty={n:sha(ROOT/n) if (ROOT/n).is_file() else None for n in sorted(names)})

def run():
    need(not(PUB/'MANIFEST.json').exists() and not(PUB/'PUBLISH_ATTEMPT.json').exists(),'Execute this nonce only once')
    before=state();write(PUB/'ROOT_STATE_BEFORE.json',before)
    files=[];stage=PUB/'staged';frozen=[]
    def add(src,kind,expected=None):
        src=Path(src);n=src.relative_to(ROOT).as_posix();h=sha(src)
        need(expected is None or expected==h,'Frozen source hash mismatch '+n)
        need(src.suffix=='.py' or kind in ('sanitized_public_aggregate','public_scope'),'No private artifact format')
        dst=stage/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        files.append(dict(repo_path=n,sha256=h,kind=kind))
        if expected:frozen.append((src,h))
    association=TASK/'context_association_risk_v1'
    a=read(association/'reviewed_jobs.json');need(a['root_scientific_review_completed'],'Root association closed')
    for name,h in a['source_hashes'].items():add(association/'snapshot'/name,'frozen_association_source',h)
    head=TASK/'baseline_recovery/composed_risk_v1/head_source/prepared_unlabelled_v2'
    hs=read(head/'HEAD_SESSION.json');hr=read(head/'reviewed_jobs.json');need(hr['root_scientific_review_completed'],'Root head closed')
    for name,h in hs['sources'].items():add(Path(hs['snapshot'])/name,'frozen_composed_head_source',h)
    rank=TASK/'rank_geometry_recovery_v1'
    rs=read(rank/'SESSION.json');need((rank/'ROOT_PRELAUNCH_GATE.json').exists() and (rank/'DRIVER.json').exists(),'New RNC independently frozen and root launched')
    for name,h in rs['sources'].items():
        if name.endswith('.py'):add(Path(rs['snapshot'])/name,'frozen_rank_geometry_source',h)
        else:
            need(name=='HISTORY_POLICY_SELECTION.json','Only declared compact policy aggregate JSON in source set')
            add(Path(rs['snapshot'])/name,'sanitized_public_aggregate',h)
    # Only fixed aggregate fields, never copy worker packets, fitted parameters,
    # row IDs, curves with per-row losses, models, predictions, CSV or ZIP.
    summaries={}
    for f,v in a['folds'].items():
        summaries[f]={k:v[k] for k in ('best_steps','best_score','best_delta_strong','latest_steps','latest_score','latest_delta_strong')}
    aggregate=dict(schema='public_overnight_context_and_rank_geometry_v1',
        association=dict(actual_new_chains=3,actual_checkpoint_points=54,completed_steps_each=32768,
            actual_historical_ordinary_chains=3,all_source_state_artifact_checks=54,
            exact_adjacent_latest_resume_links=51,saved_feature_only_forwards=6,
            optimization_rebuilt=False,selected_local_folds=summaries,candidate_qualified=False,
            independent_audit_sha256=sha(association/'readonly_review/FINAL_AUDIT_20261002T213545Z.json'),
            root_review_sha256=sha(association/'ROOT_TERMINAL_REVIEW.json'),
            diagnosis='Selected label paths are nearly constant. dev0 learns content response late while inner score worsens; dev1/2 remain nearly insensitive. This does not prove a LayerNorm cause or whole-family failure.'),
        composed_head=dict(actual_new_jobs=6,actual_checkpoint_points=78,epochs_each=120,updates_each=600,
            candidate_qualified=False,root_review_sha256=sha(head/'reviewed_jobs.json')),
        blind_representation_transfer=dict(actual_jobs=3,preselected_steps=[4096,2560,10240],
            fold_delta_vs_prefrozen_strong=[-.01526267041965923,-.0035033319448416478,-.24871531410857983],
            root_review_sha256=sha(TASK/'representation_bridge_v1/blind_transfer_v1/reviewed_jobs.json'),
            candidate_qualified=False,outer_reward_feedback=False),
        rank_geometry=dict(status='source_frozen_root_launched_check_actual_local_results',
            new_mechanism='FIT target-distance ordered RNC-inspired geometry with literal label-value weighted mean',
            paired_risks=['literal_MAE','RNC'],origins=['Time_residual','absolute_Time','independent_dual'],
            actual_planned_new_chains=18,temperature=2,finite_step_cap=32768,
            cold_minimum_observation=8192,cap_is_not_training_sufficiency=True,
            singleview_adaptation_not_full_author_benchmark=True,
            literal_kernel_primitive_is_historical_control=True,
            source_hashes=rs['sources'],session_sha256=sha(rank/'SESSION.json'),
            root_prelaunch_gate_sha256=sha(rank/'ROOT_PRELAUNCH_GATE.json'),
            primary_paper='https://arxiv.org/abs/2210.01189',author_repo='https://github.com/kaiwenzha/Rank-N-Contrast',
            scores_or_gain_not_yet_claimed=True),
        scope=dict(source_and_aggregate_only=True,official_training_only=True,
            external_weights_or_data=False,GPU_used=False,query_truth_in_worker=False,
            original689_reward=False,official_score_reward=False,outer_reward=False,
            full_Dream_RSI_RRSI_replication=False,development_folds_reused=True,
            independent_training_noise_floor_calibrated=False,new_official_score=None,
            no_rows_labels_models_predictions_CSV_ZIP_published=True))
    generated=PUB/'PUBLIC_AGGREGATE.json';write(generated,aggregate);add(generated,'sanitized_public_aggregate')
    note=PUB/'PUBLIC_SCOPE.txt'
    note.write_text('This commit contains exact frozen source and compact public aggregates only.\nThe rank-risk source is independently frozen and launched, not a completed experiment or a proven submission improvement.\nDevelopment folds are reused. Conditional same-row intervals are not independent training noise.\nRNC is adapted to one official FIT view and a literal kernel label-value decoder, not the author two-view/frozen-linear benchmark or a TabPFN foundation model.\nNo row data, labels, private parameters, models, predictions, CSVs or ZIPs are included.\n',encoding='utf-8')
    add(note,'public_scope');add(Path(__file__),'isolated_source_aggregate_publisher')
    base=remote();git(['fetch','--depth=1','origin',REF],bare=True)
    need(git(['rev-parse','FETCH_HEAD'],bare=True).strip()==base,'Remote moved during fetch')
    manifest=dict(schema='explicit_source_aggregate_fast_forward_v1',nonce=str(uuid.uuid4()),parent_actual_remote=base,
        files=files,private_artifacts_published=False,force_push=False)
    write(PUB/'MANIFEST.json',manifest);mn=PREFIX+'PUBLIC_MANIFEST.json';write(stage/mn,manifest)
    expected={r['repo_path']:r['sha256'] for r in files};expected[mn]=sha(PUB/'MANIFEST.json')
    git(['read-tree',base],bare=True,index=True)
    for n,h in sorted(expected.items()):
        need(sha(stage/n)==h,'Prepared source byte mismatch')
        blob=git(['hash-object','--no-filters','-w',str(stage/n)],bare=True).strip()
        git(['update-index','--add','--cacheinfo','100644,'+blob+','+n],bare=True,index=True)
    tree=git(['write-tree'],bare=True,index=True).strip()
    msg=PUB/'COMMIT_MESSAGE.txt';msg.write_text('Preserve completed context evidence and frozen rank-geometry research\n\nExact source and sanitized aggregates; isolated index, actual remote fast-forward parent and committed blob SHA256 gate. No private predictions or submission improvement claim.\n',encoding='utf-8')
    commit=git(['commit-tree',tree,'-p',base,'-F',str(msg)],bare=True).strip()
    changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',base,commit],bare=True).splitlines())
    need(changed and changed<=set(expected),'Only explicit source/aggregate whitelist')
    for n,h in expected.items():need(hashlib.sha256(git(['cat-file','blob',commit+':'+n],bare=True,raw=True)).hexdigest()==h,'Committed exact-byte mismatch '+n)
    for p,h in frozen:need(sha(p)==h,'Frozen source mutated during publication')
    need(state()==before,'Main state changed before push');need(remote()==base,'Remote moved before push')
    write(PUB/'COMMITTED_PAYLOAD_GATE.json',dict(passed=True,checked_paths=len(expected),all_payload_SHA256_exact=True,commit=commit,parent=base))
    write(PUB/'PUBLISH_ATTEMPT.json',dict(commit=commit,parent=base,tree=tree,changed_paths=sorted(changed),normal_fast_forward=True))
    output=git(['push','origin',commit+':'+REF],bare=True)
    (PUB/'PUSH_STDOUT.txt').write_text(output,encoding='utf-8')
    c1=remote();c2=remote();need(c1==commit==c2,'Remote double verification')
    after=state();write(PUB/'ROOT_STATE_AFTER.json',after);need(after==before,'Main HEAD/index/tracked dirty preserved')
    record=dict(remote_verified=True,remote_double_confirmed=True,commit=commit,parent=base,
        all_committed_payload_SHA256_exact=True,checked_payload_paths=len(expected),
        root_head_index_tracked_dirty_preserved=True,frozen_sources_preserved=True,
        manifest_sha256=sha(PUB/'MANIFEST.json'),force_push=False,publication_epoch=time.time(),
        commit_url='https://github.com/3371879035-lang/AI-gt/commit/'+commit)
    write(PUB/'REMOTE_RECORD.json',record);print(json.dumps(record,ensure_ascii=False))
if __name__=='__main__':run()
