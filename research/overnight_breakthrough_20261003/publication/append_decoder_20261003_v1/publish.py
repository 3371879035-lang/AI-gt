"""Prepare bounded public evidence; publish only after a root privacy gate.

--prepare-only never invokes Git. --publish uses a separate bare Git database
and this nonce's private index, the actual latest remote parent, exact payload
blob checks, a normal fast-forward push and remote read-back. A separate root
verification remains necessary before announcing successful publication.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,shutil,subprocess,time,uuid

ROOT=Path(r'D:\AI+钢铁')
TASK=ROOT/'research/overnight_breakthrough_20261003'
PUB=Path(__file__).resolve().parent
BARE=PUB.parent/'source.git'
REMOTE='https://github.com/3371879035-lang/AI-gt.git'
REF='refs/heads/codex/overnight-deep-20261003'
PREFIX='research/overnight_breakthrough_20261003/publication/append_decoder_20261003_v1/'
DECODER_NAMES=frozenset(('model.py','adapter.py','common.py','response.py',
    'test_response.py','worker.py','resource_gate.py','external_metric.py',
    'controller.py','prepare.py','protocol_test.py'))
FOLDS=('dev0','dev1','dev2')
CONTROLS=('T2','forest_time','forest_dual','C063')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def need(condition,message):
    if not condition:raise ValueError(message)
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)
def integer(value):
    need(type(value) is int and value>=0,'Finite nonnegative aggregate integer');return value
def number(value):
    need(type(value) in (int,float) and math.isfinite(value),'Finite aggregate scalar');return float(value)
def digest(value):
    need(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),'SHA256 hex');return value

def rank_summary(bindings):
    rank=TASK/'rank_geometry_recovery_v1'
    review_path=rank/'ROOT_TERMINAL_REVIEW_0705.json'
    policy_path=rank/'POLICY_CAUSAL_TERMINAL_REVIEW.json'
    review=read(review_path);policy=read(policy_path)
    need(review['root_phase_scientific_review_completed'] and review['phase_scientific_review_completed'],
         'Rank terminal root scientific review completed')
    need(not review['new_candidate_qualified'] and not review['official_score_claimed'],
         'This bounded publisher only covers the recorded non-promoted rank result')
    need(policy['terminal_running']==policy['terminal_ready']==0 and policy['terminal_chain_counts']=={'stop':18},
         'Actual18 rank chains terminal')
    need(integer(policy['terminal_completed_points'])==299,'Recorded299 points, not299 independent algorithms')
    need(sha(policy_path)==review['terminal_policy_causal_review_sha256'],'Root policy terminal hash')
    for path in (review_path,policy_path,rank/'COMPLETED.json'):
        need(path.exists(),'Completed evidence '+path.name);bindings[str(path)]=sha(path)
    need(bindings[str(rank/'COMPLETED.json')]==review['COMPLETED_sha256'],'Actual rank completed marker')
    # Only two predeclared RNC summaries of three folds; no trajectories,
    # event streams, row IDs, interval arrays or saved parameter fields copied.
    selected={}
    for origin in ('time','absolute_time'):
        rows=[]
        for fold in FOLDS:
            entries=[r for r in review['selected_terminal_sources'] if r['chain']==fold+'|'+origin+'|rnc']
            need(len(entries)==1,'One actual selected summary per declared fold/origin')
            row=entries[0]
            rows.append(dict(fold=fold,selected_step=integer(row['step']),
                own_inner_score=number(row['inner_score']),delta_vs_actual_strong=number(row['delta_strong'])))
        selected[origin]=rows
    counts=review['terminal_policy_counts']
    return dict(status='completed_root_reviewed_not_promoted',actual_stateful_chains=integer(review['total_chains']),
        experimental_configs=integer(review['experimental_configs']),actual_checkpoint_points=299,
        actual_completed_FIT_optimizer_updates=integer(review['sum_actual_completed_FIT_optimizer_updates']),
        selected_three_fold_RNC=selected,selected_residual_mean_delta_strong=number(review['RNC_Time_selected_mean_delta_strong']),
        policy=dict(dispatches=integer(counts['dispatches']),metric_feedbacks=integer(counts['metric_feedbacks']),
            feedback_model_updates_including_prior=integer(counts['feedback_model_updates_including_prior']),
            negative_stops=integer(counts['negative_stops']),administrative_caps=integer(counts['administrative_caps']),
            full_Dream_RSI_RRSI_replication=False),
        root_terminal_review_sha256=sha(review_path),policy_causal_terminal_review_sha256=sha(policy_path),
        limitations=dict(development_folds_reused=True,noise_floor_calibrated=False,
            row_bootstrap_is_independent_training_variance=False,step_cap_proves_sufficient_training=False,
            single_view_RNC_is_author_full_benchmark=False,literal_kernel_is_new_algorithm=False,
            candidate_qualified=False,outer_or_official_or689_reward=False,new_official_score=None))

def decoder_summary(bindings,source_files):
    root=TASK/'frozen_geometry_response_v1'
    tests_path=root/'TESTS.json';fit_path=root/'ACTUAL_FIT_RESPONSE_GATE.json'
    tests=read(tests_path);fit=read(fit_path)
    need(tests['passed'] and tests['test_count']==15,'Final15 synthetic response checks')
    need(fit['passed'] and len(fit['folds'])==3 and fit['optimizer_updates']==0,
         'Three source-bound FIT response engineering blocks completed')
    need(not fit['query_labels_read'] and not fit['owninner_truth_read'] and not fit['outer_truth_read']
         and not fit['new_owninner_metric_computed'] and not fit['new_predictive_FIT_metric_computed'],
         'Engineering gate contains no effectiveness metric or query truth')
    for name in ('response.py','test_response.py'):
        need(tests['source_hashes'][name]==fit['source_hashes'][name],'Toy and actual source binding')
    for path in (tests_path,fit_path):bindings[str(path)]=sha(path)
    result=dict(status='engineering_completed_not_frozen',historical_V11_estimator_transfer=True,
        new_algorithm_claim=False,paired_decoders=['constant_literal_mean','query_centered_local_linear'],
        temperature=2.,slope_ridge=.1,intercept_penalized=False,key_dimension=64,
        synthetic_checks=15,actual_FIT_blocks=3,actual_FIT_block_rows=64,encoder_optimizer_updates=0,
        query_or_owninner_or_outer_truth_used_in_engineering=False,
        TESTS_sha256=sha(tests_path),ACTUAL_FIT_RESPONSE_GATE_sha256=sha(fit_path),
        engineering_is_validation_gain=False,signed_weights_may_extrapolate=True,
        weighted_L2_mean_is_MAE_median=False,new_official_score=None)
    session_path=root/'SESSION.json'
    if not session_path.exists():
        # No loose prototype source is eligible for public staging.
        result['frozen_source_included']=False
        return result
    session=read(session_path);snapshot=Path(session['snapshot']).resolve()
    need(snapshot==(root/'snapshot').resolve(),'Only this phase self-contained snapshot')
    need(session['scope']=='own_inner_only_fixed_geometry_response_diagnostic','Bounded decoder scope')
    need(set(session['plans'])==set(FOLDS),'Exactly three fixed diagnostic worlds')
    sources=session['sources'];need(isinstance(sources,dict) and sources,'Explicit frozen decoder sources')
    need(set(sources)<=DECODER_NAMES|{'PROPOSAL.json'} and all(Path(n).name==n for n in sources),
         'Only declared .py basenames plus private proposal dependency')
    need({'response.py','model.py','adapter.py','common.py','worker.py','external_metric.py'}<=set(sources),
         'Self-contained actual decoder dependency set')
    for name,h in sources.items():
        path=snapshot/name;need(sha(path)==digest(h),'Frozen snapshot byte hash '+name)
        if name.endswith('.py'):
            source_files.append((path,'frozen_decoder_source',h))
        else:
            # Session needs this private proposal for execution. Hash-bound
            # dependency verification is allowed; its contents are never public.
            need(name=='PROPOSAL.json','No other private source dependency')
            bindings[str(path)]=h
    need(sources['response.py']==fit['source_hashes']['response.py'],'Actual response gate matches frozen response')
    bindings[str(session_path)]=sha(session_path)
    result.update(status='source_frozen_engineering_complete_metric_not_claimed',frozen_source_included=True,
        frozen_python_source_count=sum(n.endswith('.py') for n in sources),
        source_hashes={n:digest(h) for n,h in sorted(sources.items()) if n.endswith('.py')},
        SESSION_sha256=sha(session_path))
    run_dir=Path(session['run_dir']).resolve()
    need(run_dir.is_relative_to(root.resolve()),'Only exact task diagnostic run directory')
    metric_path=run_dir/'METRIC_REVIEW.json'
    if not metric_path.exists():return result
    metric=read(metric_path)
    need(metric['passed'] and metric['scope']==session['scope'] and metric['SESSION_sha256']==sha(session_path)
         and metric['source_hashes']==sources,'Completed metric source/session gate')
    need(metric['all_three_artifacts_and12_controls_gated_before_truth'] and not metric['new_algorithm_claim']
         and metric['geometry_and_ridge_never_changed_by_metric'] and not metric['outer_or_official_or_original689_used']
         and not metric['model_or_optimizer_updated'],'Only fixed own-inner diagnostic metrics')
    rows=[]
    for fold in FOLDS:
        entries=[r for r in metric['rows'] if r['fold']==fold];need(len(entries)==1,'Exactly one metric row per fold')
        row=entries[0];need(not row['decoder_or_geometry_selection_performed'],'No metric-driven decoder selection')
        need(set(row['modes'])=={'constant','local_linear'} and row['strong_kind'] in CONTROLS,'Fixed two decoder controls')
        modes={}
        for name in ('constant','local_linear'):
            v=row['modes'][name];need(set(v['delta_vs_each_control'])==set(CONTROLS),'Four matched actual controls')
            modes[name]=dict(score=number(v['metrics']['score']),wmape_iron=number(v['metrics']['wmape_iron']),
                wmape_time=number(v['metrics']['wmape_time']),delta_vs_constant=number(v['delta_vs_constant']),
                delta_vs_actual_strong=number(v['delta_vs_each_control'][row['strong_kind']]))
        rows.append(dict(fold=fold,encoder_step=integer(row['encoder_step']),modes=modes,
            actual_strong_kind=row['strong_kind'],decoder_or_geometry_selection_performed=False))
    bindings[str(metric_path)]=sha(metric_path)
    result.update(status='fixed_own_inner_diagnostic_metric_completed',own_inner_diagnostic=rows,
        METRIC_REVIEW_sha256=sha(metric_path),BATCH_PRE_METRIC_GATE_sha256=digest(metric['BATCH_PRE_METRIC_GATE_sha256']),
        outer_confirmation=False,candidate_qualified=False)
    return result

def prepare_payload():
    """Only deterministic local text generation, no Git/remote/process tools."""
    need(not(PUB/'PUBLISH_ATTEMPT.json').exists() and not(PUB/'REMOTE_RECORD.json').exists(),'Do not replace executed nonce')
    bindings={};sources=[]
    aggregate=dict(schema='public_completed_RNC_and_fixed_decoder_diagnostic_v1',
        rank_geometry=rank_summary(bindings),frozen_geometry_response=decoder_summary(bindings,sources),
        privacy=dict(source_and_compact_aggregate_only=True,no_rows_ids_labels_weights_models_FITmemory_predictions_CSV_ZIP=True),
        scope=dict(official_training_only=True,external_data_or_weights=False,GPU_used=False,
            official_score_reward=False,outer_reward=False,original689_reward=False,
            development_folds_reused=True,full_Dream_RSI_RRSI_replication=False))
    aggregate_path=PUB/'PUBLIC_AGGREGATE.json';write(aggregate_path,aggregate)
    note=PUB/'PUBLIC_SCOPE.txt'
    note.write_text('Exact frozen Python source and explicit compact scalar aggregates only.\n'
        'RNC terminal299 points represent18 stateful chains, not299 independent algorithms.\n'
        'The local-linear response estimator already exists in historicalV11; transfer to fixedRNC geometry is a mechanism diagnostic.\n'
        'Engineering checks do not establish validation improvement. Own-inner development folds are reused.\n'
        'No official score, new qualified candidate, outer confirmation or fullDream-RSI/RRSI replication is claimed.\n'
        'No row IDs, labels, tensors, fitted weights, FIT memory, private full proposal, model, prediction, CSV or ZIP is copied.\n',encoding='utf-8')
    sources.extend(((aggregate_path,'sanitized_public_aggregate',sha(aggregate_path)),
        (note,'public_scope',sha(note)),(Path(__file__).resolve(),'isolated_source_aggregate_publisher',sha(__file__))))
    entries=[]
    for src,kind,h in sources:
        src=src.resolve();need(src.is_relative_to(ROOT.resolve()),'Task-only source path')
        path=src.relative_to(ROOT.resolve()).as_posix();need(sha(src)==h,'Prepared exact source bytes')
        entries.append(dict(repo_path=path,sha256=h,kind=kind,local_source=str(src)))
    need(len({v['repo_path'] for v in entries})==len(entries),'Unique explicit public whitelist')
    plan=dict(schema='decoder_append_explicit_public_payload_plan_v1',publisher_sha256=sha(__file__),
        remote=REMOTE,ref=REF,files=sorted(entries,key=lambda v:v['repo_path']),
        private_evidence_bindings=bindings,Git_called=False,source_and_aggregate_only=True,
        force_push=False,root_privacy_gate_required=True,root_remote_verification_required=True)
    write(PUB/'PUBLIC_PAYLOAD_PLAN.json',plan)
    return plan

def require_root_privacy_gate(plan):
    gate_path=PUB/'ROOT_SOURCE_PRIVACY_GATE.json';gate=read(gate_path)
    need(gate['passed'] and gate['reviewer']=='root','Root independently reviewed public source privacy')
    need(gate['publisher_sha256']==sha(__file__) and gate['public_payload_plan_sha256']==sha(PUB/'PUBLIC_PAYLOAD_PLAN.json'),
         'Privacy gate binds actual publisher and exact plan')
    expected={v['repo_path']:v['sha256'] for v in plan['files']}
    need(gate['reviewed_files']==expected and gate['no_private_rows_labels_models_predictions_weights'],
         'Root reviewed every exact public payload')
    return gate_path

def git(args,bare=False,index=False,raw=False):
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    if index:env['GIT_INDEX_FILE']=str(PUB/'isolated.index')
    proc=subprocess.run(['git']+(['--git-dir',str(BARE)] if bare else [])+list(args),cwd=ROOT,
        env=env,capture_output=True,text=not raw,encoding=None if raw else 'utf-8',check=True)
    return proc.stdout
def remote():
    rows=git(['ls-remote','--heads',REMOTE,REF]).strip().splitlines()
    need(len(rows)==1,'Exactly one actual existing remote branch')
    commit,ref=rows[0].split();need(ref==REF,'Actual intended remote ref');return commit
def state():
    gd=Path(git(['rev-parse','--absolute-git-dir']).strip())
    names=set(git(['diff','--name-only','-z']).split('\0'))|set(git(['diff','--cached','--name-only','-z']).split('\0'))
    names.discard('')
    return dict(head=git(['rev-parse','HEAD']).strip(),symbolic_head=git(['symbolic-ref','HEAD']).strip(),
        index_sha256=sha(gd/'index'),tracked_dirty={n:sha(ROOT/n) if (ROOT/n).is_file() else None for n in sorted(names)})

def publish():
    # Never implicitly refresh a privacy-reviewed plan: changed evidence/source
    # requires another prepare-only and root gate. No Git before these checks.
    plan=read(PUB/'PUBLIC_PAYLOAD_PLAN.json');gate_path=require_root_privacy_gate(plan)
    need(not(PUB/'PUBLISH_ATTEMPT.json').exists() and not(PUB/'MANIFEST.json').exists(),'Execute nonce once')
    need(plan['publisher_sha256']==sha(__file__) and plan['remote']==REMOTE and plan['ref']==REF,'Current publisher plan')
    for entry in plan['files']:need(sha(entry['local_source'])==entry['sha256'],'Public payload changed after root review')
    for path,h in plan['private_evidence_bindings'].items():need(sha(path)==h,'Evidence changed; rebuild compact plan and root review')
    need(BARE.is_dir(),'Previously initialized isolated bare source repository')
    before=state();write(PUB/'ROOT_STATE_BEFORE.json',before)
    stage=PUB/'staged';expected={}
    for entry in plan['files']:
        path=entry['repo_path'];target=stage/path;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(entry['local_source'],target);need(sha(target)==entry['sha256'],'Staged byte hash')
        expected[path]=entry['sha256']
    base=remote();git(['fetch','--depth=1',REMOTE,REF],bare=True)
    need(git(['rev-parse','FETCH_HEAD'],bare=True).strip()==base,'Remote changed while fetching')
    public_files=[{k:v[k] for k in ('repo_path','sha256','kind')} for v in plan['files']]
    manifest=dict(schema='decoder_source_aggregate_fast_forward_v1',nonce=str(uuid.uuid4()),
        actual_latest_remote_parent=base,files=public_files,source_and_aggregate_only=True,
        private_artifacts_published=False,force_push=False,root_source_privacy_gate_sha256=sha(gate_path))
    write(PUB/'MANIFEST.json',manifest)
    manifest_path=PREFIX+'PUBLIC_MANIFEST.json';write(stage/manifest_path,manifest)
    expected[manifest_path]=sha(PUB/'MANIFEST.json')
    git(['read-tree',base],bare=True,index=True)
    for path,h in sorted(expected.items()):
        need(sha(stage/path)==h,'Prepared byte mismatch')
        blob=git(['hash-object','--no-filters','-w',str(stage/path)],bare=True).strip()
        git(['update-index','--add','--cacheinfo','100644,'+blob+','+path],bare=True,index=True)
    tree=git(['write-tree'],bare=True,index=True).strip()
    message=PUB/'COMMIT_MESSAGE.txt';message.write_text(
        'Preserve completed RNC evidence and fixed geometry response diagnostics\n\n'
        'Exact frozen Python source and bounded public aggregate only. Root source privacy gate, isolated index, actual remote fast-forward parent and exact committed blob checks. No private data or qualified submission claim.\n',encoding='utf-8')
    commit=git(['commit-tree',tree,'-p',base,'-F',str(message)],bare=True).strip()
    changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',base,commit],bare=True).splitlines())
    need(changed and changed<=set(expected),'Only explicit public whitelist changed')
    for path,h in expected.items():
        need(hashlib.sha256(git(['cat-file','blob',commit+':'+path],bare=True,raw=True)).hexdigest()==h,
             'Committed exact-byte SHA256 '+path)
    for entry in plan['files']:need(sha(entry['local_source'])==entry['sha256'],'Frozen source changed while staging')
    for path,h in plan['private_evidence_bindings'].items():need(sha(path)==h,'Evidence changed before push')
    need(state()==before,'Main HEAD/index/tracked dirty changed before push')
    need(remote()==base,'Actual remote advanced; prepare fresh parent instead of forcing')
    write(PUB/'COMMITTED_PAYLOAD_GATE.json',dict(passed=True,commit=commit,parent=base,
        checked_payload_paths=len(expected),all_committed_blob_SHA256_exact=True,
        only_explicit_public_paths=True,root_privacy_gate_sha256=sha(gate_path)))
    write(PUB/'PUBLISH_ATTEMPT.json',dict(commit=commit,parent=base,tree=tree,changed_paths=sorted(changed),
        normal_fast_forward=True,force_push=False))
    output=git(['push',REMOTE,commit+':'+REF],bare=True)
    (PUB/'PUSH_STDOUT.txt').write_text(output,encoding='utf-8')
    first=remote();second=remote();need(first==second==commit,'Actual remote double readback')
    after=state();write(PUB/'ROOT_STATE_AFTER.json',after);need(after==before,'Main HEAD/index/tracked dirty preserved')
    record=dict(remote_verified_by_publisher=True,remote_double_confirmed=True,commit=commit,parent=base,
        all_payload_blob_SHA256_exact=True,checked_payload_paths=len(expected),
        root_head_index_tracked_dirty_preserved=True,force_push=False,
        manifest_sha256=sha(PUB/'MANIFEST.json'),privacy_gate_sha256=sha(gate_path),
        root_independent_publication_verification_required=True,root_verified=False,
        publication_epoch=time.time(),commit_url='https://github.com/3371879035-lang/AI-gt/commit/'+commit)
    write(PUB/'REMOTE_RECORD.json',record);print(json.dumps(record,ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--prepare-only',action='store_true')
    choice.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.prepare_only:
        plan=prepare_payload();print(json.dumps(dict(prepared_only=True,Git_called=False,
            public_payload_paths=len(plan['files']),plan_sha256=sha(PUB/'PUBLIC_PAYLOAD_PLAN.json'),
            publisher_sha256=sha(__file__),root_privacy_gate_required=True),ensure_ascii=False))
    else:publish()

if __name__=='__main__':main()
