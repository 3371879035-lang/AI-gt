from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_25.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=309:
        raise ValueError('Read actual constructive feedback first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('agop_feature_machine_tests',{}).get('passed')!=7:
        raise ValueError('Missing AGOP contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={'agop_feature_machine.py':ROOT/'agop_feature_machine.py','experiment_worker.py':ROOT/'warm_worker_template.py'}
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=26,jobs=15,new_configurations_and_controls=5,
      source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_25.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
      causal_rationale='ConstructiveMLP beats samecapacityflat3/3 by.103564/.058445/.166084 but stilllosesW07 .217/.285/.154 andAttentionlosesMLP3/3. Residual13/0/6 notbeneficial. Earlierexactkernel evidence changedlength/variance but not supervised gradientgeometry. User explicitlyauthorized primaryGitHubmethodsearch; xRFMauthoralgorithm provides a distinct predictor-gradient featurelearning mechanism, not repetition of priorNCA/marginal-likelihood RBF.',
      mechanism='Fit-local globalLaplaceKRR alternates exactCholesky(K+.01I)alpha=normalizedTime with AGOP(mean gradient outer product) over current-fit support rows. Fullnumeric21x21metric learns coupled directions, diagonalcontrol onlyfieldscales, fixedidentitycontrol has no learnedmetric. NormalizeAGOPbymaxdiagonal, preservePSD and fixnominalspout onehot identityblock. Six predictor solves maximum, innerphysicalTimeMAE chooses0..6, outerfit rebuilds fulltrajectory fromscratch to selectediteration.',
      controls=[
       'E304fullnumericAGOP versus E305diagonalAGOP isolates couplednumeric directions; preprocessing/target/link/penalty/bandwidth/iterationceiling identical. Numerical AGOP gradients are in encoded coordinates, not claims about raw clipped derivatives or physical causal influence.',
       'E304fullnumericAGOP versus E306fixedidentity isolates supervisedfeaturemetric learning from the sameLaplaceKRR start. Identity re-solving yields identical prediction afteriteration1, not a newepoch or seed.',
       'E307physical fullAGOP versus E304logfull changes response coordinate and currentfitcenter/scale, not loss-only with fixedinitialization.',
       'E308lawfulphysicalOOFresidual fullAGOP changes origin; centerexactzero and iteration0exactmatchedparent. AllIronvalues remain matchedW07 exactly.'
      ],
      fit_boundary='Median/IQR numericfill/scale clipped[-8,8], nominalcategorylevels andunknownonehot, supportmemory, fitmedianpairwise bandwidth and responsecenter/std allcurrentfit-only. Query population andlabels never update any metric orcoefficient. Initial metric identity; bandwidthfixed alongtrajectory and rebuilt onouterfit. Supervised AGOP fit-sample gradients legitimately see fitlabels viaKRR, not querylabels. Laplace self/zero-distance derivatives explicitlyzero, distancecancellation resolved at floatingpointresolution.',
      objective='NativeKRR regularized squared normalizedcoordinate loss; AGOP geometry varies with that predictor, not an exactL1 risk optimizer. Inner selection is exactphysicalTimeMAE, allsix inspected withoutbest-dependent fitting. Physical residual OOF dependency acknowledged. Logexpclamp[-10,12] is declarednumeric safeguard. Failclosed materialnonPSD or linear solve relative residual>1e-7. No fullxRFM tree/adaptivebandwidth/sqrtM optimization/PC/fullDream claim.',
      diagnostics='Read allfit/selection/refit curves, exactrelative solve residuals, numericmetric eigenvalues/offdiagonalactivation/movement, whetherchoseniteration advancesbeyondfirstidentitysolve, in-fit/querygap andsamefoldcontrols. Positive delta onlyiteration0constant or exactparent is not learnedgain. No unseenworld/finalholdout claim from reuseddev3folds.',
      primary_sources=['https://github.com/dmbeaglehole/xRFM/blob/main/ALGORITHM.md','https://github.com/dmbeaglehole/xRFM/blob/main/xrfm/rfm_src/recursive_feature_machine.py'],
      source_borrowing='Architectureformula only, customindependentlywritten numpy/scipyCPUsource; noexternalcodeinstalled, datasetsdownloaded, weightsused or remoteinference.',
      tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),resource_smoke_sha256=sha(ROOT/'AGOP_RESOURCE_SMOKE.json'),
      tests_scope='Analytic fullmetric Laplace gradient versusfinite differences andselfzero; actualnumericAGOP/PSD/nominalblock; exactsolve+identitycontrol; querypopulation/innerlabel isolation; refitcurrentfitstats/support; residualzero+reload+callback+budget. Engineering evidence, no scientificbenefit yet. Pre-freeze duplicatecurvekeyword fixed.',
      resource='1377rows synthetic sixiteration CPU smoke1.523s, callbackRSS.251GB, notcontinuouspeak/effect. Conservative1.3GBadmission plusobservedRSS/5GBreserve andworker1thread. Existingowneddaemon only, foreignfiles/processes untouched.',
      status='tested/frozen; dispatch after source/aggregate publication; effect unknown',LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,
      official_scores_used=False,full_Dream_RSI_RRSI=False,full_xRFM=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_26_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E304_FullAGOPLogFeatureMachine',dict()),('E305_DiagonalAGOPLogControl',dict(metric='diagonal')),
      ('E306_IdentityMetricLogControl',dict(metric='identity')),('E307_FullAGOPPhysicalControl',dict(link='physical')),
      ('E308_FullAGOPOOFResidual',dict(origin='residual',link='physical')))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='agop_feature_machine.py',config=c,
              root=str(ROOT),fold=fold,seed=261002,order=2500+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
              parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
              feedback_sha256=sha(ROOT/'REVIEW_25.json'),proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
              exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
              claims_scope='LOCAL ONLY; customglobalAGOPRFM; reuseddev; fullpaper/PC/Dreamfalse',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_26.json',jobs)
    print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_26_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_26.json').read_text('utf8'));proposal=ROOT/'BATCH_26_PROPOSAL.json'
    for j in jobs:
        if j['proposal_sha256']!=sha(proposal):raise ValueError('Proposal changed')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(proposal),existing_controller_only=True))
    print(json.dumps(dict(dispatched=len(jobs),controller_action='existing daemon only')))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dispatch',action='store_true');dispatch() if parser.parse_args().dispatch else prepare()
