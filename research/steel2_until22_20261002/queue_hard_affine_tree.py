"""Freeze custom hard conditional regression; dispatch after publication."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    feedback=ROOT/'REVIEW_40.json'
    if not feedback.exists():raise ValueError('Missing actual ensemble evidence')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['hard_affine_tree_tests']
    if tests['passed']!=9 or tests['source_sha256']!=sha(ROOT/'hard_affine_tree.py') or tests['tests_sha256']!=sha(ROOT/'test_hard_affine_tree.py'):
        raise ValueError('Current source lacks bound contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ['hard_affine_tree.py','projection_ridge_response.py','model_common.py']}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=41,jobs=20,source_hash=digest,
        status='tested frozen hard conditional affine-leaf pilots; effects unknown',feedback_sha256=sha(feedback),selected_policy=policy['selected_policy'],
        rationale='Batch40 all12 below W07. Input-gate learning helps opencontrols but ensemble coupling harms MLPbothfolds and Attentionmixed; fit error cancellation does not transfer. Coupled gates keepnearlyall22fields, memberonly selects9-12. Stop unchanged count/auxweight/cost/seeds. Test feature use conditional on discrete regimes rather than another global gate/densebody. Dedicated Iron origin and lawful OOF-residual origins expand beyond the recent Time-only exploration.',
        mechanism='Sixteen depth3 complete non-oblivious hard axis-aligned trees with independently fit-local Poisson-bootstrap CART initialization, minleaf24 and.75feature search fraction. Each of7nodes/tree has its own feature choice and threshold. Forward hardmax selector and strict value>threshold branch produce exactlyoneleaf/example/tree; backward uses declared biased softmax/softsign surrogate. Local affine leaf response starts at current-fit weighted median target and ridge10 weighted-deviation slope, centered on local weighted featuremeans. Learn selectors/thresholds and leaf intercept/slopes jointly under target physicalL1/current-fit targetSTD plus.001 mean slope-square penalty. Uniform physical ensemblemean; no instancewise learned weights. Direct target begins at its fit median; residual begins at lawful current-fit W07 OOF innovations and adds its matching queryparent. Other target unchanged exactly.',
        controls=['E372HardAffineAllTime versus E373sameinitializedFrozenRoutes: same bootstrap/CART/leaf parameters/selection policy; only routing gradients disabled. E374SoftBranches shares initialization/parameter budget but softsign branchforward rather than hard leaf assignment; featurechooser remains hard-forward with surrogate.',
                  'E375HardTimeSchema uses historical nine numeric Timefields plus nominalonehot; changes input representation, not label-derived new schema. E376/E377hard/frozen Time residual learn only current-fit OOF innovations, same lawful W07 queryparent; explicit parentidentity is an inner-selection candidate.',
                  'E378/E379hard/frozen direct Iron use allfields and Ironlabels only. E380/E381hard/frozen Iron residual use current-fit IronOOF innovations. Dedicated targetMAE chooses epoch; Time cannot choose Ironcheckpoint or viceversa.'],
        historical_difference='Batch10 already tested sparsemax soft oblique oblivious interaction partitions plus Attention/PC. This has hard one-feature forward decisions, node-specific non-oblivious conditions and local affine leaf risk; it is not a renamed NODE parameter run. Earlier honest affine forest has fixed greedy partitions and leaf OOF correction; this jointly changes routing by a declared surrogate. Earlier OrderedCatBoost is sequential native tree boosting, not simultaneous route/leaf gradients.',
        primary_sources=['https://s-marton.github.io/files/paper_grande.pdf','https://github.com/s-marton/GRANDE','https://arxiv.org/abs/2309.17130'],
        attribution='Marton etal ICLR2024 GRANDE/GradTree supplies hard axis-aligned arithmetic routing with straight-through gradients and scaled softsign idea. Independently written custom regression uses bootstrap-CART initialization, affine leaves and uniform physical risk; it omits paper instancewise weighting/classification recipe and is not a full reproduction. Read primary paper/authorrepository only; no external code run, weights/data fetched.',
        data_boundary='Actual official current-fit features/targetlabels alone initialize allCART trees, bootstrap weights, weightedmedians/localaffine slopes/centers, nominaldictionary/scales and learn gradients. Bootstrap is observation reweighting, not synthetic trainingdata. Residual fitting receives lawful samefit OOF parent only, not deploymentteacher; outerquerylabels never passed. Inner targetMAE selects fit-initialized epoch0 or1..160; residual additionally considers exactparentidentity. Epoch0 tree is already label-fit, never falsely called untrainedparent. Fixedouterrefit rebuilds entire treeinitialization/statistics using chosenbudget/enabled flag. Allother targetvalues copiedexact. No fullOOF shift/test label reverseengineering/officialreward/outputcalibration/rowedit/externalweights/RL.',
        diagnostics='Truehard assignment oneleaf/tree, route mass, changing featureindices/thresholds, local affine slope magnitude, target fit/queryMAE and exactcontrols. STE backward is biased and not the true mathematical derivative of hardforward; tests explicitly demonstrate that distinction. Sparse/changedroutes are not accuracy. Query labels are evaluationonly. No PC/Kstep evidence for this batch.',
        tests=tests,engineering_only=True,resource='Twenty pilots10arms x2alreadyreused folds; existing exact-verified2228controller,1.1GBfuturepeak+measuredRSS/thread1/reserve5GB/CPUheadroom.1377row syntheticengineering fixture16trees2epochs measuredpeak~.384GB; not effect evidence or full160epoch peakbound. No foreignAI process/file/Gitindex/HEAD changes.',
        stop_rule='Validnegative switches learning/representation/origin rather than unchanged depth/treecount/ridge/STEtemperature/seed rotation. Reuseddevs and232prefix232suffix historyreplay are not independentworlds/untouchedconfirmations.',
        LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True,source_designed_by_Codex=True,full_Dream_RSI_RRSI=False)
    p=ROOT/'BATCH_41_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=[('E372_HardAffineAll_Time',{}),('E373_FrozenAffineAll_Time',{'routing':'frozen'}),('E374_SoftBranchesAll_Time',{'routing':'soft'}),
          ('E375_HardAffineSchema_Time',{'field_schema':'time'}),('E376_HardAffineResidual_Time',{'field_schema':'time','origin':'residual'}),
          ('E377_FrozenAffineResidual_Time',{'field_schema':'time','origin':'residual','routing':'frozen'}),
          ('E378_HardAffineAll_Iron',{'target':'iron'}),('E379_FrozenAffineAll_Iron',{'target':'iron','routing':'frozen'}),
          ('E380_HardAffineResidual_Iron',{'target':'iron','origin':'residual'}),('E381_FrozenAffineResidual_Iron',{'target':'iron','origin':'residual','routing':'frozen'})]
    for i,(eid,c) in enumerate(arms):
        for j,f in enumerate(['dev0','dev1']):
            pd=ROOT/'data/parents_w07'/f;meta=json.loads((pd/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+f,experiment_id=eid,module='hard_affine_tree.py',config=c,root=str(ROOT),fold=f,seed=261002,
                order=-4100+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(pd/'predictions.npz'),parent_metadata_sha256=sha(pd/'metadata.json'),
                feedback_sha256=sha(feedback),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/hard conditional affineleaf learning/dedicated target labels/two reused devs/STE surrogate not exactgradient',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_41.json',jobs);print(json.dumps(dict(frozen_jobs=20,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_41_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired authorization')
    receipt=json.loads((ROOT/'PUBLISH_STATE.json').read_text('utf8'))
    if receipt.get('status')!='published' or not receipt.get('commit'):raise ValueError('Source publication not confirmed')
    jobs=json.loads((ROOT/'FROZEN_JOBS_41.json').read_text('utf8'));manifest=json.loads((ROOT/'PUBLISH_MANIFEST.json').read_text('utf8'))
    published={q['path']:q['sha256'] for q in manifest['files']}
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_41_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            path=Path(j['source_directory'])/n
            if sha(path)!=d:raise ValueError('Frozen source changed')
            if published.get('research/steel2_until22_20261002/'+path.relative_to(ROOT).as_posix())!=d:raise ValueError('Frozen source not published')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(ROOT/'BATCH_41_PROPOSAL.json'),
        source_publication_commit=receipt['commit'],source_publication_time=receipt.get('time'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=20,existing_daemon_only=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
