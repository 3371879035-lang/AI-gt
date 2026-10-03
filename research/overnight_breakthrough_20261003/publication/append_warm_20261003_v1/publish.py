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
PREFIX='research/overnight_breakthrough_20261003/publication/append_warm_20261003_v1/'
WARM_NAMES=frozenset(('model.py','adapter.py','common.py','resource_gate.py','worker.py','controller.py','external_metric.py','policy.py','inherited_policy.py','prepare.py','protocol_test.py'))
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

def warm_summary(bindings,source_files):
    root=TASK/'warm_support_risk_v1'
    sp=root/'SESSION.json';cp=root/'COMPLETED.json';rp=root/'ROOT_TERMINAL_REVIEW.json'
    ap=root/'COMPLETED_WARM_MECHANISM_REVIEW.json'
    s,c,r,a=read(sp),read(cp),read(rp),read(ap)
    need(c['completed_segments']==40 and c['counts']=={'stop':6},'Actual completed40 points/6chains')
    need(r['root_scientific_review_completed'] and r['independent_artifact_audit_completed'] and r['sources_exact'],'Root scientific/artifact close completed')
    need(r['completed_checkpoint_points']==40 and r['actual_new_MAE_updates']==43008,'Exact recorded count scope')
    need(not r['new_candidate_promoted'] and not r['new_ZIP_created'] and not r['outer_refit_authorized'],'No qualified candidate or outer result')
    need(a['actual_chains']==6 and a['actual_checkpoint_points']==40 and a['actual_additional_FIT_updates']==43008 and a['source_hashes']==s['sources'],'Read-only scalar analysis source/count exact')
    need(a['SESSION_sha256']==sha(sp) and a['COMPLETED_sha256']==sha(cp),'Actual immutable evidence bindings')
    snapshot=Path(s['snapshot']).resolve();need(snapshot==(root/'snapshot').resolve(),'Exact own frozen source directory')
    need({n for n in s['sources'] if n.endswith('.py')}==WARM_NAMES,'Explicit11-source whitelist')
    for n,h in s['sources'].items():
        need(Path(n).name==n and sha(snapshot/n)==digest(h),'Frozen dependency source exact')
        if n.endswith('.py'):source_files.append((snapshot/n,'frozen_warm_source',h))
        else:need(n in ('INHERITED_HISTORY_POLICY_SELECTION.json','WARM_POLICY_SELECTION.json'),'Private source dependency hash only')
    for path in (sp,cp,rp,ap):bindings[str(path)]=sha(path)
    rows=[]
    for q in a['points']:
        need(q['fold'] in FOLDS and q['support_role'] in ('sampled96','all_fit_minus_Q32'),'Bounded checkpoint categories')
        rows.append(dict(fold=q['fold'],support_role=q['support_role'],base_RNC_step=integer(q['base_RNC_step']),additional_MAE_steps=integer(q['additional_MAE_steps']),
            FIT_score=number(q['FIT_score']),own_inner_score=number(q['own_inner_score']),delta_vs_actual_strong=number(q['delta_vs_actual_strong']),
            inference_effective_support=number(q['inference_effective_support']),RESULT_sha256=digest(q['RESULT_sha256'])))
    need(len(rows)==40,'Only exact40 checkpoint aggregates')
    selected=[]
    for q in a['chains']:
        sel=q['selected'];selected.append(dict(fold=q['fold'],support_role=q['support_role'],additional_updates=integer(q['new_updates']),
            selected_additional_step=integer(q['selected_additional_steps']),selected_own_inner_score=number(sel['own_inner_score']),
            selected_delta_vs_actual_strong=number(sel['delta_vs_actual_strong']),selected_gain_vs_RNC_start=number(q['selected_gain_vs_initial'])))
    need(len(selected)==6 and all(q['selected_delta_vs_actual_strong']<0 for q in selected),'All six selected points below strong controls')
    return dict(status='root_scientific_closed_not_promoted',experimental_configs=2,actual_stateful_chains=6,actual_checkpoint_points=40,
        actual_additional_FIT_optimizer_updates=43008,completed_points=rows,selected_six_chains=selected,
        strict_same_source_AdamW_RNG_continuation=True,cold_models_in_this_phase=0,
        root_terminal_review_sha256=sha(rp),independent_artifact_audit_sha256=digest(r['independent_audit_sha256']),
        scalar_mechanism_review_sha256=sha(ap),SESSION_sha256=sha(sp),source_hashes={n:h for n,h in s['sources'].items() if n.endswith('.py')},
        limitations=dict(development_folds_reused=True,encoder_saw_all_FIT_targets=True,conditional_row_bootstrap_is_independent_training_variance=False,
            step_cap_proves_sufficient_training=False,support_change_gain_demonstrated_against_strong=False,GPU_cause_proven=False,full_TabPFN_or_Dream_RSI_RRSI=False,
            official_score_claimed=False,qualified_candidate=False,outer_confirmation=False,original689_reward=False,new_official_score=None))

def prepare_payload():
    """Local deterministic public text only; no Git/process/network operations."""
    need(not(PUB/'PUBLISH_ATTEMPT.json').exists() and not(PUB/'REMOTE_RECORD.json').exists(),'Never rerun an executed nonce')
    bindings={};sources=[]
    aggregate=dict(schema='public_completed_warm_support_risk_source_scalar_v1',warm_support=warm_summary(bindings,sources),
        privacy=dict(source_and_compact_aggregate_only=True,no_rows_ids_labels_weights_models_FITmemory_predictions_CSV_ZIP=True),
        scope=dict(official_training_only=True,external_data_or_weights=False,GPU_used=False,official_outer_or_original689_reward=False))
    ap=PUB/'PUBLIC_AGGREGATE.json';write(ap,aggregate)
    note=PUB/'PUBLIC_SCOPE.txt';note.write_text(
        'Frozen11 Python sources and compact40 checkpoint scalar aggregates only.\n'
        '40 points are6 stateful chains/2 support-role configurations, not40 algorithms.\n'
        '43008 actual additional MAE updates preserve selected RNC model/AdamW/RNG states.\n'
        'Both selected support-role branches remain below actual samefold strong controls. No qualified candidate, new ZIP, outer confirmation or official score is claimed.\n'
        'Development folds are reused; source budget caps do not prove convergence; CPU speed is not a measured cause and no GPU run occurred.\n'
        'No SESSION, private proposal, arrays, row IDs/labels, fitted parameters, memory, models, predictions, loss arrays, CSV or ZIP is included.\n',encoding='utf-8')
    sources.extend(((ap,'sanitized_public_aggregate',sha(ap)),(note,'public_scope',sha(note)),(Path(__file__).resolve(),'isolated_source_aggregate_publisher',sha(__file__))))
    entries=[]
    for src,kind,h in sources:
        src=src.resolve();need(src.is_relative_to(ROOT.resolve()) and sha(src)==h,'Own task exact public source')
        entries.append(dict(repo_path=src.relative_to(ROOT.resolve()).as_posix(),sha256=h,kind=kind,local_source=str(src)))
    need(len(entries)==14 and len({v['repo_path'] for v in entries})==14,'Unique exact14-file public whitelist')
    plan=dict(schema='warm_append_explicit_public_payload_plan_v1',publisher_sha256=sha(__file__),remote=REMOTE,ref=REF,
        files=sorted(entries,key=lambda x:x['repo_path']),private_evidence_bindings=bindings,Git_called=False,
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
    manifest=dict(schema='warm_source_aggregate_fast_forward_v1',nonce=str(uuid.uuid4()),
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
        'Preserve completed stateful warm support-risk source and bounded evidence\n\n'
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
