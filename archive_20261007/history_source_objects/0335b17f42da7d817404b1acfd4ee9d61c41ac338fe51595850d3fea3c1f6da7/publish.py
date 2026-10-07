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
PREFIX='research/overnight_breakthrough_20261003/publication/append_crossfit_20261003_v1/'
RUNTIME_NAMES=frozenset(('model.py','canonical_adapter.py','adapter.py','common.py','resource_gate.py','worker.py','controller.py','external_metric.py','policy.py','inherited_policy.py','prepare.py','protocol_test.py'))
FOLDS=('dev0','dev1','dev2')
RUNGS=(0,256,1024,2048,4096,8192)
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

def crossfit_summary(bindings,source_files):
    root=TASK/'crossfit_geometry_transfer_v1'
    paths={name:root/name for name in ('SESSION.json','COMPLETED.json','STATE.json','ROOT_TERMINAL_REVIEW.json','MODEL_TESTS.json')}
    s,c,state,r,tests=[read(paths[name]) for name in paths]
    need(r['root_scientific_review_completed'] and r['independent_artifact_audit_completed'] and r['sources_exact'],'Root scientific/artifact close completed')
    need(r['completed_checkpoint_points']==18 and r['actual_new_encoder_updates']==49152,'Root count scope:18 points/49152 encoder updates')
    need(not r['new_candidate_promoted'] and not r['new_ZIP_created'] and not r['outer_refit_authorized'],'No candidate, ZIP or outer confirmation promoted')
    need(c['completed_segments']==state['completed_segments']==18 and c['counts']=={'stop':3},'Actual finite18 points/3 stopped paired chains')
    need(c['source_hashes']==s['sources'] and c['actual_logical_chains']==3 and c['actual_cold_encoders']==6 and c['new_experimental_configs']==1,'Correct counts and completed source identity')
    need(not c['GPU_used'] and not c['outer_or_official_reward'] and c['paired_self_only_diagnostic'],'Declared scientific scope')
    snapshot=Path(s['snapshot']).resolve();need(snapshot==(root/'snapshot').resolve(),'Exact own frozen source directory')
    need({name for name in s['sources'] if name.endswith('.py')}==RUNTIME_NAMES,'Explicit12 runtime-source whitelist')
    for name,h in s['sources'].items():
        need(Path(name).name==name and sha(snapshot/name)==digest(h),'Frozen dependency source exact')
        if name.endswith('.py'):source_files.append((snapshot/name,'frozen_crossfit_runtime_source',h))
        else:need(name in ('INHERITED_HISTORY_POLICY_SELECTION.json','CROSSFIT_POLICY_SELECTION.json'),'Policy JSON hash only; never public copy')
    need(tests['passed'] and tests['count']==15 and tests['actual_FIT_optimizer_updates']==0 and tests['only_synthetic_data'],'Actual source-bound15 synthetic model gates')
    testpath=root/'test_model.py';testsha=digest(tests['source_hashes']['test_model.py'])
    need(sha(testpath)==testsha and all(tests['source_hashes'][name]==s['sources'][name] for name in ('model.py','canonical_adapter.py','adapter.py','common.py')),'Toy gate source bound to completed model')
    source_files.append((testpath,'gate_bound_toy_test_source',testsha))
    audit_sha=digest(r['independent_audit_sha256']);matches=[p for p in (root/'independent_audit').glob('*.json') if sha(p)==audit_sha]
    need(len(matches)==1,'One actual root-bound independent audit receipt')
    audit=read(matches[0]);need(audit['passed'] and audit['source_hashes']==s['sources'] and audit['points_verified']==audit['fresh_saved_forward_points_verified']==18,'Actual all18 saved-forward/state/artifact audit passed')
    need(audit['optimizer_updates']==0 and not audit['training_trajectory_reconstructed'] and not audit['query_truth_loaded'] and not audit['owninner_target_values_loaded'],'Read-only audit scope, not full optimization replay')
    for path in (*paths.values(),matches[0]):bindings[str(path)]=sha(path)
    need(set(state['jobs'])=={'pair_'+fold for fold in FOLDS},'Exactly3 actual paired chains')
    rows=[];summaries=[];total=0;all_primary_negative=True
    for fold in FOLDS:
        job=state['jobs']['pair_'+fold];need(job['status']=='stop' and job['completed_steps']==8192 and job['per_encoder_steps']==8192 and job['total_encoder_optimizer_updates']==16384,'Both real cold models complete the declared cap')
        need(job['rungs']==list(RUNGS) and job['new_points']==6,'Exact6 complete states per paired chain')
        total+=integer(job['total_encoder_optimizer_updates']);pointrows={}
        for step in RUNGS:
            directory=root/'results'/('pair_'+fold+'__to'+str(step));rp=directory/'RESULT.json';mp=directory/'INNER_METRIC.json';result,metric=read(rp),read(mp)
            need(result['fold']==fold and result['completed_steps']==result['per_encoder_steps']==step and result['total_encoder_optimizer_updates']==2*step,'Exact point fold/dual-counter')
            need(result['sources']==metric['source_hashes']==s['sources'] and metric['worker_RESULT_sha256']==sha(rp),'Actual completed result/metric/source binding')
            need(result['worker_query_truth_physically_absent'] and not result['query_labels_in_optimizer'] and not result['self_branch_used_for_reward'] and result['old_Iron_exact'] and result['save_load_exact'],'Completed worker role/isolation claims')
            need(metric['scope']=='own_inner_only_external_metric' and not metric['self_branch_used_for_reward'],'External disjoint reward and same-point self control')
            strong=metric['strongest_registered_own_inner_control'];need(strong['kind'] in CONTROLS and strong['actual_frozen_sources_exact'] and strong['actual_IDs_exact'],'Actual matching samefold strong control')
            disjoint=number(metric['metrics']['score']);selfscore=number(metric['paired_self_metrics']['score']);strongscore=number(strong['metrics']['score'])
            row=dict(fold=fold,per_encoder_steps=integer(step),total_encoder_updates_at_point=integer(2*step),
                FIT_disjoint_score=number(result['latest_fit_metrics']['disjoint']['score']),FIT_self_score=number(result['latest_fit_metrics']['self']['score']),
                own_inner_disjoint_score=disjoint,own_inner_self_score=selfscore,disjoint_minus_self_score=number(metric['paired_disjoint_minus_self']['gain']),
                delta_disjoint_vs_actual_strong=number(strong['candidate_combined_delta']),actual_strong_score=strongscore,actual_strong_kind=strong['kind'],
                segment_elapsed_seconds=number(result['elapsed_seconds']),RESULT_sha256=sha(rp),INNER_METRIC_sha256=sha(mp))
            need(abs(row['delta_disjoint_vs_actual_strong']-(disjoint-strongscore))<1e-9 and abs(row['disjoint_minus_self_score']-(disjoint-selfscore))<1e-9,'Stored paired deltas match bounded scalar equations')
            rows.append(row);pointrows[step]=row;bindings[str(rp)]=sha(rp);bindings[str(mp)]=sha(mp)
        selected=integer(job['best_steps']);need(selected in pointrows and abs(pointrows[selected]['own_inner_disjoint_score']-number(job['best_metrics']['score']))<1e-9,'Only actual disjoint own-inner choice used')
        best=pointrows[selected];endpoint=pointrows[8192];all_primary_negative&=best['delta_disjoint_vs_actual_strong']<0
        for decoder in ('disjoint','self'):
            score=best['own_inner_'+decoder+'_score'];summaries.append(dict(fold=fold,decoder=decoder,
                own_inner_selected_per_encoder_step=selected,selection_rule='actual disjoint own-inner selected point; self is paired at that same state',
                selected_own_inner_score=score,selected_delta_vs_actual_strong=score-best['actual_strong_score'],
                endpoint_own_inner_score=endpoint['own_inner_'+decoder+'_score'],self_used_for_reward=False,
                RESULT_sha256=best['RESULT_sha256'],INNER_METRIC_sha256=best['INNER_METRIC_sha256']))
    need(len(rows)==18 and len(summaries)==6 and total==49152 and all_primary_negative,'Exact18 points/6 role summaries; no strong-parent promotion')
    return dict(status='root_scientific_closed_not_promoted',frozen_runtime_python_sources=12,gate_bound_toy_test_sources=1,
        new_experimental_configs=1,actual_paired_stateful_chains=3,actual_cold_encoders=6,actual_checkpoint_points=18,
        actual_new_encoder_optimizer_updates=total,completed_points=rows,six_same_selected_state_branch_diagnostics=summaries,
        primary_decoder='fixed_disjoint_role_swap_average',self_control_used_for_reward=False,
        own_role_counts_by_fold={'dev0':[550,550],'dev1':[550,550],'dev2':[550,550]},unused_labelblind_remainder_counts=[0,1,1],
        source_hashes={name:h for name,h in s['sources'].items() if name.endswith('.py')},gate_bound_test_source_sha256=testsha,
        private_policy_dependencies_hash_only={name:h for name,h in s['sources'].items() if not name.endswith('.py')},
        SESSION_sha256=sha(paths['SESSION.json']),ROOT_TERMINAL_REVIEW_sha256=sha(paths['ROOT_TERMINAL_REVIEW.json']),
        independent_artifact_audit_sha256=audit_sha,model_test_receipt_sha256=sha(paths['MODEL_TESTS.json']),
        limitations=dict(known_V36_role_transfer_not_new_algorithm=True,one_view_RNC_is_declared_adaptation=True,
            each_encoder_only_own_role_labels_statistics_units=True,opposite_labels_only_frozen_literal_response=True,
            full_FIT_comparison_confounded_by_label_count_statistics_and_two_model_average=True,
            development_folds_reused=True,conditional_row_bootstrap_is_independent_training_variance=False,
            optimizer_trajectory_reconstructed=False,step_cap_proves_sufficient_training=False,GPU_cause_proven=False,
            full_TabPFN_or_Dream_RSI_RRSI=False,official_score_claimed=False,qualified_candidate=False,outer_confirmation=False,
            original689_reward=False,new_official_score=None))

def prepare_template():
    need(not(PUB/'PUBLISH_ATTEMPT.json').exists() and not(PUB/'REMOTE_RECORD.json').exists(),'Never rerun an executed nonce')
    template=dict(schema='public_completed_crossfit_role_source_scalar_v1',status='template_waiting_for_root_scientific_close',
        final_payload_prepared=False,Git_called=False,remote_accessed=False,
        planned_counts=dict(frozen_runtime_python_sources=12,gate_bound_toy_test_sources=1,logical_chains=3,cold_encoders=6,
            checkpoint_points=18,encoder_updates=49152,public_payload_files=16,public_manifest_files=1),
        completed_points=[],six_same_selected_state_branch_diagnostics=[],
        root_closure_required_fields=['root_scientific_review_completed','independent_artifact_audit_completed','sources_exact',
            'completed_checkpoint_points','actual_new_encoder_updates','new_candidate_promoted','new_ZIP_created','outer_refit_authorized','independent_audit_sha256'],
        no_private_rows_labels_IDs_units_weights_models_memory_checkpoints_predictions_loss_arrays_CSV_ZIP=True,
        status_is_not_ready_or_published=True,score_or_candidate_promoted=False)
    write(PUB/'PUBLIC_AGGREGATE_TEMPLATE.json',template)
    return template

def prepare_payload():
    """Local deterministic public text only; no Git/process/network operations."""
    need(not(PUB/'PUBLISH_ATTEMPT.json').exists() and not(PUB/'REMOTE_RECORD.json').exists(),'Never rerun an executed nonce')
    bindings={};sources=[]
    aggregate=dict(schema='public_completed_crossfit_role_source_scalar_v1',crossfit_geometry=crossfit_summary(bindings,sources),
        privacy=dict(source_and_compact_aggregate_only=True,no_rows_ids_labels_units_weights_models_FITmemory_predictions_CSV_ZIP=True),
        scope=dict(official_training_only=True,external_data_or_weights=False,GPU_used=False,official_outer_or_original689_reward=False))
    ap=PUB/'PUBLIC_AGGREGATE.json';write(ap,aggregate)
    note=PUB/'PUBLIC_SCOPE.txt';note.write_text(
        'Exact12 frozen runtime Python sources plus1 source-bound synthetic test, and bounded18 checkpoint scalar aggregates only.\n'
        '18 points are3 paired stateful chains/6 cold encoders/1 known V36 role-transfer configuration, not18 algorithms.\n'
        '49152 actual new encoder updates; main disjoint own-inner selection only; self is same-state paired diagnostic and never reward.\n'
        'All selected primary disjoint points remain below actual samefold strong controls. No candidate, ZIP, outer confirmation or official score promoted.\n'
        'Full-FIT comparisons have label-budget, fitted-statistics and two-model-average confounds; reused development folds and cap do not establish convergence or independent training noise.\n'
        'No SESSION, private proposals/results/configs, policy JSON contents, row IDs/labels/units, fitted weights, memory, models, predictions, loss arrays, CSV or ZIP is copied.\n',encoding='utf-8')
    sources.extend(((ap,'sanitized_public_aggregate',sha(ap)),(note,'public_scope',sha(note)),(Path(__file__).resolve(),'isolated_source_aggregate_publisher',sha(__file__))))
    entries=[]
    for src,kind,h in sources:
        src=src.resolve();need(src.is_relative_to(ROOT.resolve()) and sha(src)==h,'Own task exact public source')
        entries.append(dict(repo_path=src.relative_to(ROOT.resolve()).as_posix(),sha256=h,kind=kind,local_source=str(src)))
    need(len(entries)==16 and len({entry['repo_path'] for entry in entries})==16,'Unique exact16-file public whitelist')
    plan=dict(schema='crossfit_append_explicit_public_payload_plan_v1',publisher_sha256=sha(__file__),remote=REMOTE,ref=REF,
        files=sorted(entries,key=lambda entry:entry['repo_path']),private_evidence_bindings=bindings,Git_called=False,
        source_and_aggregate_only=True,force_push=False,root_privacy_gate_required=True,root_remote_verification_required=True)
    write(PUB/'PUBLIC_PAYLOAD_PLAN.json',plan);return plan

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
    for key in ('GIT_INDEX_FILE','GIT_DIR','GIT_WORK_TREE'):env.pop(key,None)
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
    manifest=dict(schema='crossfit_source_aggregate_fast_forward_v1',nonce=str(uuid.uuid4()),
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
        'Preserve completed cold crossfit geometry role-transfer source and bounded evidence\n\n'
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
    choice.add_argument('--prepare-template',action='store_true')
    choice.add_argument('--prepare-only',action='store_true')
    choice.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.prepare_template:
        template=prepare_template();print(json.dumps(dict(template_only=True,Git_called=False,remote_accessed=False,final_payload_prepared=False)))
    elif args.prepare_only:
        plan=prepare_payload();print(json.dumps(dict(prepared_only=True,Git_called=False,
            public_payload_paths=len(plan['files']),plan_sha256=sha(PUB/'PUBLIC_PAYLOAD_PLAN.json'),
            publisher_sha256=sha(__file__),root_privacy_gate_required=True),ensure_ascii=False))
    else:publish()

if __name__=='__main__':main()
