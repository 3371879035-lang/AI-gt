"""Single source-only append using a fresh index and existing isolated bare store."""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,time,uuid

ROOT=Path(r'D:\AI+钢铁')
TASK=ROOT/'research/overnight_breakthrough_20261003'
BASEPUB=TASK/'publication'
PUB=Path(__file__).resolve().parent
PREFIX='research/overnight_breakthrough_20261003/'
PUBLIC_PREFIX=PREFIX+'publication/append_causal_20261003_v1/'
REMOTE='https://github.com/3371879035-lang/AI-gt.git'
BRANCH='codex/overnight-deep-20261003'
REF='refs/heads/'+BRANCH
EXCLUDED={'canonical_source/source/baseline_lineage.json','canonical_source/source/expert_training_decisions.json'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(x,m):
    if not x:raise ValueError(m)
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def git(args,bare=False,index=False,check=True):
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
    if index:env['GIT_INDEX_FILE']=str(PUB/'append.index')
    cmd=['git']+(['--git-dir',str(BASEPUB/'source.git')] if bare else [])+list(args)
    p=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='strict')
    if check and p.returncode:raise RuntimeError('Git failed '+repr(args[:3])+': '+p.stderr[-3000:])
    return p
def root_state():
    gd=Path(git(['rev-parse','--absolute-git-dir']).stdout.strip())
    names=set(git(['diff','--name-only','-z']).stdout.split('\0'))|set(git(['diff','--cached','--name-only','-z']).stdout.split('\0'));names.discard('')
    return dict(head=git(['rev-parse','HEAD']).stdout.strip(),symbolic_head=git(['symbolic-ref','HEAD']).stdout.strip(),
        index_sha256=sha(gd/'index'),tracked_dirty={n:sha(ROOT/n) if(ROOT/n).is_file() else None for n in sorted(names)})
def remote_head():
    lines=git(['ls-remote','--heads',REMOTE,REF]).stdout.strip().splitlines();require(len(lines)==1,'Actual required remote ref')
    value,ref=lines[0].split();require(ref==REF and re.fullmatch('[0-9a-f]{40}',value),'Remote identity');return value
def scan_json(x):
    forbidden={'fit_x','fit_y','query_x','selection_y','outer_y','query_ids','fit_ids','row_ids','indices','split','weights','parameters','tensors','prediction','predictions','normalized_loss','checkpoint_path','parent_checkpoint','directions','knots','coefs'}
    if isinstance(x,dict):
        require(not(set(x)&forbidden),'Forbidden public aggregate key')
        for v in x.values():scan_json(v)
    elif isinstance(x,list):
        require(len(x)<=40,'Potential row-level array')
        for v in x:scan_json(v)
    elif isinstance(x,str):require(not re.search(r'[CD]:[\\/]',x),'Local runtime path in aggregate')
    else:require(x is None or isinstance(x,(bool,int,float)),'Unsupported aggregate value')
def source_scan(path):
    require(path.suffix in('.py','.json') and path.stat().st_size<100000,'Narrow source whitelist')
    text=path.read_text(encoding='utf-8-sig')
    require(not re.search(r'gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,}|-----BEGIN (?:RSA|OPENSSH) PRIVATE KEY-----',text),'Credential-like payload')
    if path.suffix=='.py':compile(text,str(path),'exec')
def public_file(name,value):
    scan_json(value);p=PUB/'generated'/name;write(p,value);return p
def compact_checks(path,keys=('checks',)):
    z=read(path);names=z.get('checks',[]);require(z.get('passed') is True or z.get('status')=='passed','Actual passing gate')
    names=[v['name'] if isinstance(v,dict) else v for v in names]
    return dict(passed=True,count=len(names),checks=names,source_receipt_sha256=sha(path),scope='Engineering validity; not score improvement')
def prepare():
    require(not(PUB/'MANIFEST.json').exists() and not(PUB/'REMOTE_RECORD.json').exists(),'One append nonce only; no overwrite')
    require((BASEPUB/'source.git').is_dir(),'Existing isolated Git store required')
    nonce=str(uuid.uuid4());rep=TASK/'representation_recovery_v1';cache=TASK/'baseline_recovery/composed_risk_v1'
    rs=read(rep/'SESSION.json');cs=read(cache/'SESSION.json');root=read(TASK/'ROOT_PRELAUNCH_0335.json')
    require(root['passed'] and root['no_scientific_gain_claim'],'Root prelaunch approved')
    require(root['representation']['sources']==rs['sources'] and root['strict_cache']['sources']==cs['sources'],'Root approved actual source identities')
    require(root['representation']['session_sha256']==sha(rep/'SESSION.json') and root['strict_cache']['session_sha256']==sha(cache/'SESSION.json'),'Private session unchanged')
    privacy=read(BASEPUB/'SOURCE_PRIVACY_REVIEW_0325.json')
    require(privacy.get('status')=='PASS_WITH_TWO_METADATA_HASH_ONLY_EXCLUSIONS' and privacy['files_checked']==32
        and privacy['source_files_approved']==30 and privacy['source_mutated'] is False,'Independent exact public source gate')
    mappings=[];identity={};private={}
    for base,s,prefix in((rep,rs,'representation_recovery_v1/'),(cache,cs,'baseline_recovery/composed_risk_v1/')):
        for name,h in s['sources'].items():
            p=Path(s['snapshot'])/name;require(sha(p)==h,'Actual frozen source changed '+prefix+name)
            target=PREFIX+prefix+name;identity[prefix+name]=h
            if base==cache and name in EXCLUDED:
                private[prefix+name]=dict(sha256=h,content_published=False,reason='Private historical lineage/selected expert metadata kept as hash-only local provenance dependency')
            else:source_scan(p);mappings.append((p,target,'frozen_source_or_recipe'))
    require(len(identity)==32 and len(mappings)==30 and len(private)==2,'Exact audited source whitelist')
    gate=dict(schema='causal_source_prelaunch_engineering_v1',passed=True,at=root['at'],source_review_sha256=sha(TASK/'ROOT_PRELAUNCH_0335.json'),
        representation=dict(new_causal_factors=2,new_factorial_configs=3,new_chains=9,existing_complete_controls_retrained=0,
            worker_query_truth_physically_absent=True,external_own_inner_metrics=True,source_count=10,
            independent_prelaunch_receipt_sha256=sha(rep/'INDEPENDENT_PRELAUNCH_REVIEW.json')),
        strict_cache=dict(new_member_jobs=root['strict_cache']['new_jobs']['member'],new_canonical_jobs=root['strict_cache']['new_jobs']['canonical'],
            unique_capsules=root['strict_cache']['unique_capsules'],required_main_FIT_calquery_exclusion_passed=True,
            reused_member_count=cs['reused_member_count'],reused_canonical_count=cs['reused_canonical_count'],
            cache_start_is_not_head_training=True,head_training_requires_READY_and_new_gate=True),
        own_resource_contract=root['resource_limits'],shared_resource_source_sha256=root['shared_resource_source'],
        root_inspection=root['root_source_inspection'],no_new_optimizer_calls_in_prelaunch_review=True,
        query_truth_read_in_prelaunch=False,outer_or_official_reward=False,no_scientific_gain_claim=True,
        status_scope='Prelaunch source review followed by root-only launch; this record is not a current live process claim')
    diag=read(TASK/'ROOT_MECHANISM_DIAGNOSTIC_REVIEW.json')
    diagnostic=dict(schema='causal_mechanism_diagnostic_public_aggregate_v1',source_review_sha256=sha(TASK/'ROOT_MECHANISM_DIAGNOSTIC_REVIEW.json'),
        source_evidence_sha256=diag['evidence_sha256'],at=diag['at'],measured_immutable_checkpoint_step=diag['scope']['immutable_completed_checkpoint_step'],
        observed=diag['observed'],optimizer_calls=0,new_training_in_diagnostic=False,outer_truth_read=False,official_feedback_used=False,
        representation_followup='Two-factor pairing: absolute/residual support labels and zero-output raw-query bypass, with original source-bound row-only control.',
        composed_risk_followup='Final-composition risk versus original expert risk at an actual same-FIT C063 warm origin; strict row-excluded fully calibrated W07 parent needed.',
        uncertainty='Measured collapse and risk-interface discrepancy motivate experiments, but do not establish optimization cause or generalization benefit.',
        no_complete_TabPFN_DreamRSI_RRSI_claim=True,no_independent_noise_floor=True)
    v2path=TASK/'orchestration/deep_v2_run/ROOT_CURVE_INTERPRETATION.json';v2=read(v2path);require(v2['root_scientific_review_completed'],'Actual V2 root closed')
    families=[]
    for row in v2['complete_actual_families']:
        families.append({k:row[k] for k in ('family','fold','new_segments','completed_steps','selected_steps','selected_metrics','latest_metrics','selected_combined_deltas','first14336_to_latest_combined_gain','latest_to_best_score_gap')})
    completed=dict(schema='completed_V2_public_root_audit_v1',source_review_sha256=sha(v2path),audit_sha256=v2['audit_sha256'],at=v2['at'],
        actual_new_segments=v2['actual_new_segments'],source_curve_events_ID_latest_best_hashes_exact=v2['source_curve_events_ID_latest_best_hashes_exact'],
        actual_completed_families=families,interpretation=v2['interpretation'],new_candidate_qualified=False,official_score=None,
        full_training_trajectories_rebuilt=False,all_saved_latest_best_forward_and_checkpoint_state_audited=True,
        metric_scope='Reused local own-inner folds only; not an official score or a new independent confirmation')
    checks=dict(schema='compact_causal_necessary_engineering_gates_v1',representation_model=compact_checks(rep/'TESTS.json'),
        resource_protocol=compact_checks(rep/'RESOURCE_TESTS.json'),worker_controller_protocol=compact_checks(rep/'CONTROLLER_TESTS.json'),
        cache=compact_checks(cache/'ENGINEERING_CHECKS.json'),source_privacy_review_sha256=sha(BASEPUB/'SOURCE_PRIVACY_REVIEW_0325.json'),
        representation_pre_freeze_repair_sha256=sha(rep/'PRE_FREEZE_ENGINEERING_REPAIRS.json'),
        controller_pre_freeze_repair_sha256=sha(rep/'CONTROLLER_PRE_FREEZE_REPAIR.json'),
        cache_pre_freeze_repair_sha256=sha(cache/'PRE_FREEZE_ENGINEERING_REPAIRS.json'),
        claim_scope='Model/protocol/resource checks are engineering evidence, not a score improvement')
    provenance=dict(schema='frozen_source_hashes_and_private_dependencies_v1',source_hashes=identity,private_hash_only_dependencies=private,
        canonical_source_origin='Archived local self-trained pipeline components; actual source bytes and lineage independently reviewed. No external model weights included.',
        source_privacy_review_sha256=sha(BASEPUB/'SOURCE_PRIVACY_REVIEW_0325.json'),public_source_or_recipe_count=30,hash_only_dependency_count=2,
        external_weights=False,organizer_raw_data_published=False,trained_models_published=False,
        license_scope='Preserve existing repository and local source provenance; no claim to a full upstream implementation or a new upstream license grant')
    for name,value in(('PUBLIC_ROOT_PRELAUNCH.json',gate),('PUBLIC_CAUSAL_DIAGNOSTIC.json',diagnostic),('PUBLIC_V2_COMPLETED_AUDIT.json',completed),
        ('PUBLIC_ENGINEERING_GATES.json',checks),('PUBLIC_FROZEN_SOURCE_HASHES.json',provenance)):
        mappings.append((public_file(name,value),PUBLIC_PREFIX+name,'new_compact_public_aggregate'))
    text='''Source-only causal continuation append, 2026-10-03\n\nThis append publishes 30 reviewed frozen implementation/recipe files and hashes\nof all32 frozen sources. Two private historical metadata dependencies,\nbaseline_lineage.json and expert_training_decisions.json, remain local.\nNo organizer data, row-role indices, labels, FIT memory, tensors, private\ncheckpoint, prediction, per-row loss, CSV or submission ZIP is published.\n\nRepresentation recovery repairs two measured interface hypotheses using an\nactual row-only Transformer base: independent query numeric/category readout,\nand lawful FIT OOF residual support labels. Original risk/seed/lr/context/AdamW\nremain fixed. Four factorial roles share allocation/initialization, but inactive\nreadout is not equal active capacity. The original complete14336-step trajectory\nis reused only within its actual budget; three new roles form nine chains.\nLatest model/AdamW/RNG resume; own-inner best_source is selected externally.\nWorker has only5-key blind data and never reads query truth.\n\nComposition-risk preparation first trains missing legal INNER teacher cache\ncomponents. Cache execution is not new head training. Only after cache READY\nand a new source/role gate may the independently prepared head line start.\nOriginal own-FIT warm expert is in-sample, while calibrated parent must be\nstrictly row-excluded. This is not end-to-end episode honesty.\n\nReproduce locally only with organizer-authorized training data and lawful\nprivate parent capsules/metadata. Immutable sources are hash-listed here.\nUse D:/python/python.exe -X utf8 -B. Check engineering gates, prepare a separate\nnew source/session, and only then run its single controller. Do not restart a\ncompleted job or modify a running snapshot. Private cache/session/checkpoints\nare intentionally not included, so this Git backup alone is not a turnkey\nmodel artifact or an official submission candidate.\n\nShared WORKER_START.lock protects only the recorded own-task worker start\ntransaction. Global14 workers, single-thread, Hidden/BelowNormal, CPU<=92%\nand freeRAM>=3GiB are launch gates. Uncertain identities/half-written locks\nfail closed. Resource management is engineering, not a learned research policy.\n\nV2 finished20 actual continuation segments and four chains; its root summary\nreports retained historical best and reused local-development metrics. No new\nqualified model or official score follows from that audit. The new causal\nlines have root-approved sources and were launched separately; this backup\ndoes not claim finished new models or a score gain. No outer/official/original689\nfeedback enters training or policy. No full TabPFN/DreamRSI/RRSI replication\nis claimed, and no GPU, external weights or competition upload occurs here.\n'''
    p=PUB/'generated/PUBLIC_README.txt';p.write_text(text,encoding='utf-8');mappings.append((p,PUBLIC_PREFIX+'PUBLIC_README.txt','public_method_and_reproduction_scope'))
    mappings.append((Path(__file__),PUBLIC_PREFIX+'publish_append.py','explicit_isolated_index_publisher_source'))
    stage=PUB/'staged';entries=[]
    for src,target,kind in mappings:
        require(target.startswith(PREFIX) and '..' not in Path(target).parts,'Explicit task path only')
        payload=stage/target;payload.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,payload)
        entries.append(dict(repo_path=target,sha256=sha(payload),bytes=payload.stat().st_size,kind=kind))
    require(len({r['repo_path'] for r in entries})==len(entries),'Unique explicit paths')
    manifest=dict(schema='fixed_source_only_causal_append_whitelist_v1',nonce=nonce,branch=BRANCH,actual_remote_at_prepare=remote_head(),
        files=entries,source_identity_count=32,published_frozen_source_count=30,private_dependencies=private,
        exclusions=['rawdata','labels','rowlists','runtime SESSION/STATE/jobs','OOF/capsules','FIT memory','model/checkpoint/optimizer','prediction/rowloss','CSV/ZIP'],
        force_push=False,root_index_staging=False,existing_records_overwritten=False)
    write(PUB/'MANIFEST.json',manifest);write(stage/(PUBLIC_PREFIX+'PUBLIC_MANIFEST.json'),manifest)
    write(PUB/'ROOT_STATE_BEFORE.json',root_state())
    print(json.dumps(dict(prepared=True,nonce=nonce,public_paths=len(entries)+1,manifest_sha256=sha(PUB/'MANIFEST.json')),ensure_ascii=False))
def publish():
    require(not(PUB/'REMOTE_RECORD.json').exists() and not(PUB/'PUBLISH_ATTEMPT.json').exists(),'One publication attempt per append nonce')
    m=read(PUB/'MANIFEST.json');expected={r['repo_path'] for r in m['files']}|{PUBLIC_PREFIX+'PUBLIC_MANIFEST.json'}
    for r in m['files']:require(sha(PUB/'staged'/r['repo_path'])==r['sha256'],'Prepared whitelist changed')
    before=read(PUB/'ROOT_STATE_BEFORE.json');require(root_state()==before,'Root state changed before isolated publication')
    base=remote_head();require(base,'Actual latest remote required')
    git(['fetch','--depth=1','origin',REF],bare=True);require(git(['rev-parse','FETCH_HEAD'],bare=True).stdout.strip()==base,'Remote moved during fetch; stop for new explicit append')
    git(['read-tree',base],bare=True,index=True)
    for path in sorted(expected):
        blob=git(['hash-object','-w',str(PUB/'staged'/path)],bare=True).stdout.strip()
        git(['update-index','--add','--cacheinfo','100644,'+blob+','+path],bare=True,index=True)
    tree=git(['write-tree'],bare=True,index=True).stdout.strip();message=PUB/'COMMIT_MESSAGE.txt'
    message.write_text('Add source-bound causal representation and composition-risk preparation\n\nPublish reviewed frozen code and compact prelaunch, diagnostic and completed-audit summaries. Preserve private data/model artifacts and all root checkout/index changes.\n',encoding='utf-8')
    commit=git(['commit-tree',tree,'-p',base,'-F',str(message)],bare=True).stdout.strip()
    changed=set(git(['diff-tree','--no-commit-id','--name-only','-r',base,commit],bare=True).stdout.splitlines())
    require(changed and changed<=expected,'Unexpected changed paths');require(git(['rev-list','--parents','-n','1',commit],bare=True).stdout.strip()==commit+' '+base,'Exact latest remote parent')
    require(remote_head()==base,'Remote moved before push; no force or duplicate push')
    write(PUB/'PUBLISH_ATTEMPT.json',dict(nonce=m['nonce'],commit=commit,parent=base,tree=tree,changed_paths=sorted(changed),normal_fast_forward_only=True))
    pushed=git(['push','origin',commit+':'+REF],bare=True,check=False)
    write(PUB/'PUSH_RESULT.json',dict(returncode=pushed.returncode,stderr=pushed.stderr[-4000:],stdout=pushed.stdout[-1000:]))
    require(pushed.returncode==0,'Normal push rejected; inspect preserved attempt, do not force or repeat')
    confirm1=remote_head();confirm2=remote_head();require(confirm1==commit==confirm2,'Two independent remote confirmations must equal commit')
    after=root_state();write(PUB/'ROOT_STATE_AFTER.json',after);require(after==before,'Root HEAD/index/tracked dirty changed; inspect before preservation claim')
    record=dict(remote_verified=True,remote_double_confirmed=True,nonce=m['nonce'],remote=REMOTE,branch=BRANCH,commit=commit,parent=base,tree=tree,
        confirmed_remote_reads=[confirm1,confirm2],committed_paths=sorted(changed),manifest_sha256=sha(PUB/'MANIFEST.json'),
        root_head_index_tracked_dirty_preserved=True,force_push=False,new_score_claim=False,publication_epoch=time.time(),
        publication_scope='30 reviewed frozen source/recipe files plus compact aggregates; 2 private dependencies hash-only',
        commit_url='https://github.com/3371879035-lang/AI-gt/commit/'+commit,
        public_manifest_url='https://github.com/3371879035-lang/AI-gt/blob/'+commit+'/'+PUBLIC_PREFIX+'PUBLIC_MANIFEST.json')
    write(PUB/'REMOTE_RECORD.json',record);print(json.dumps(dict(remote_verified=True,remote_double_confirmed=True,commit=commit,parent=base,changed_paths=len(changed)),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','publish'));a=p.parse_args();prepare() if a.action=='prepare' else publish()
