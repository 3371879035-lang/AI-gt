"""A prospective parent-dependent mechanism edit, not a parameter/seed rotation."""
import hashlib,json,shutil,argparse,psutil
from pathlib import Path
from datetime import datetime,timezone
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()

def prepare():
    if (ROOT/'BATCH_45_PROPOSAL.json').exists():raise FileExistsError('Already frozen')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['aligned_crossfit_committee_tests']
    if tests['passed']!=7 or tests['source_sha256']!=sha(ROOT/'aligned_crossfit_committee.py') or tests['tests_sha256']!=sha(ROOT/'test_aligned_crossfit_committee.py'):raise ValueError('Tests/source mismatch')
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    if len(reviewed)!=514:raise ValueError('Unreviewed feedback')
    old=json.loads((ROOT/'BATCH_44_PROPOSAL.json').read_text('utf8'))
    feedback=ROOT/'REVIEW_44.json'
    origins={n:ROOT/n for n in ('aligned_crossfit_committee.py','crossfit_disagreement_routing.py','member_objective.py','model_common.py','projection_ridge_response.py')}
    origins['experiment_worker.py']=ROOT/'routing_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    src=ROOT/'snapshots'/digest[:20];src.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dst=src/n
        if dst.exists() and sha(dst)!=files[n]:raise ValueError('Frozen file changed')
        if not dst.exists():shutil.copyfile(p,dst)
    proposal=dict(time=now(),batch=45,jobs=2,source_hash=digest,feedback_sha256=sha(feedback),tests=tests,
        causal_rationale='E396 gates actually learn OOF features but fail inner generalization and select epoch0 in bothfolds. Meta-fit teachers are complement-trained, whereas query serving substitutes full-fit teachers. This creates an untested function/disagreement shift. Deepen this identified mechanism before retiring the family; do not rotate width/rate/seed.',
        mechanism='Split currentfit into3 teacher/meta-fit partitions. For each component reconstruct13 own declared teacher recipes on its2/3 complement with complement-only inner stop and refit; export actual final weights and preprocessing from the sealed own source. Its gate trains on only the disjoint1/3 rows and their matching W07OOF residuals. The SAME13 frozen functions are used on innerselection/outerquery for that component. Aggregate the3 signed conditional correction functions at serving, anchored to samefold W07. No full-currentfit teacher substitution, output shift, convex constraint or small amplitude cap.',
        exact_control='Each component has a separately trained global signed disagreement vector; gradients are disjoint and separately clipped. Context and global3-component committees each select their own epoch0..160 by inner TimeMAE only. Refit follows fixed selectedbudgets and rebuilds all39 teachers within currentouterfit. Worker evaluates the global control afterward, never chooses by outer results. Iron remains exactly parent, epoch0 alltargets exactparent.',
        causal_limits='Against batch44 this changes teacher-serving alignment AND gate data partitioning AND committee averaging. It cannot isolate a pure distribution-shift effect. Each gate now has1/3 meta-fit rows, a possible higher-variance disadvantage. Existingdev0/dev1 are reused, not untouched confirm. Source has no PC; full Dream/RRSI search loop is not implemented by adding this source edit.',
        boundary='Warm checkpoint identities/metadata/source/fit IDs are validated, then only their prescribed recipe and seeds are retained. Rebuilt committee checkpoints train only complement rows, no meta-fit target in any teacher stage/statistics/stop. Fullfit warm weights do NOT serve this model. Gate selection labels only chooseepoch; outerquery targets never passed. Parent OOF is the same lawful source. All source/teacher hashes retained, query-independent fit checked, saved models self-contained. Official scores are archival only.',
        resource='Existing owned2228daemon only, worker1thread/5GBreserve/CPUheadroom/dynamic load. Estimate1.1GB plus observedRSS; synthetic1377row2member/3component smoke .373GB is not full13member runtime or memory bound. No otherAI operations.',
        stop_rule='No unchanged parameter/seed rotation; read actual samefunction traces and meta-fit/query curves. 22point prevents newstarts, activejobs mayfinish. Unknown gain, no candidate or96.53promise.',
        code_ancestor_source_hash=old['source_hash'],model_parent_recipe_hash='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2',
        feedback_informed_by=['REVIEW_44.json'],retained_verified_components=['fit-local own teacher recipe','crossfit exclusion','unrestricted signed disagreement','independent global control','epoch0 identity'],
        changed_component='teacher/meta-fit/serving partition graph and exact frozen teacher function persistence',
        source_designed_by_Codex=True,LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,full_Dream_RSI_RRSI=False,
        state='TESTED FROZEN, not yet queued or scored')
    save(ROOT/'BATCH_45_PROPOSAL.json',proposal)
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'));jobs=[]
    for i,f in enumerate(('dev0','dev1')):
        d=ROOT/'data/parents_w07'/f;meta=json.loads((d/'metadata.json').read_text('utf8'));eid='E397_AlignedDisjointTeacherCommittee'
        jobs.append(dict(job_id=eid+'__'+f,experiment_id=eid,module='aligned_crossfit_committee.py',config={},root=str(ROOT),fold=f,seed=261002,order=-4500+i,
            source_directory=str(src),source_hash=digest,source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
            parent_prediction_sha256=sha(d/'predictions.npz'),parent_metadata_sha256=sha(d/'metadata.json'),requires_warm_experts=True,
            warm_manifest_sha256=sha(ROOT/'data/warm_experts'/f/'manifest.json'),feedback_sha256=sha(feedback),proposal_sha256=sha(ROOT/'BATCH_45_PROPOSAL.json'),created_at=now(),
            hypothesis=proposal['mechanism'],exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
            code_ancestor_source_hash=old['source_hash'],claims_scope='LOCAL ONLY / prospective ancestry / retained exact teachers / reused dev',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_45.json',jobs)
    save(ROOT/'DISCOVERY_NODE_45.json',dict(record_type='prospective actual code/feedback ancestry',node='E397',created_at=now(),source_hash=digest,
        code_ancestor=dict(node='E396',source_hash=old['source_hash'],actual_reused_file='crossfit_disagreement_routing.py',hash=sha(ROOT/'crossfit_disagreement_routing.py')),
        model_comparator_parent=proposal['model_parent_recipe_hash'],feedback_informed_by=proposal['feedback_informed_by'],
        retained_verified_components=proposal['retained_verified_components'],changed_component=proposal['changed_component'],
        invented_historical_tree=False,full_search_controller_integration=False,predictive_effect='unknown',children=[]))
    settings=json.loads((ROOT/'SETTINGS.json').read_text('utf8'));settings['worker_memory_estimates_gb']['aligned_crossfit_committee.py']=1.1;save(ROOT/'SETTINGS.json',settings)
    print(json.dumps(dict(frozen=2,source_hash=digest,queued=False)))

def dispatch():
    if (ROOT/'BATCH_45_DISPATCH.json').exists():raise FileExistsError('Duplicate dispatch')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Deadline')
    ctl=json.loads((ROOT/'controller.json').read_text('utf8'));p=psutil.Process(ctl['pid'])
    if abs(p.create_time()-ctl['create_time'])>.01 or p.exe().casefold()!=r'D:\python\python.exe'.casefold() or p.cmdline()!=[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'runner.py'),'daemon']:raise ValueError('Wrong daemon identity')
    receipt=json.loads((ROOT/'PUBLISH_STATE.json').read_text('utf8'));published={f['path']:f['sha256'] for f in json.loads((ROOT/'PUBLISH_MANIFEST.json').read_text('utf8'))['files']}
    if receipt['status']!='published':raise ValueError('Not published')
    jobs=json.loads((ROOT/'FROZEN_JOBS_45.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_45_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            path=Path(j['source_directory'])/n
            if sha(path)!=d or published.get('research/steel2_until22_20261002/'+path.relative_to(ROOT).as_posix())!=d:raise ValueError('Not frozen/published')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(ROOT/'BATCH_45_DISPATCH.json',dict(time=now(),job_ids=[j['job_id'] for j in jobs],source_publication_commit=receipt['commit'],source_publication_time=receipt['time'],verified_pid=p.pid,verified_create_time=p.create_time(),existing_daemon_only=True))
    print(json.dumps(dict(queued=2,daemon_pid=p.pid,published_source=receipt['commit'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
