"""Separate freeze/publication from dispatch; leave execution to existing daemon."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_19.json').read_text('utf8'))
    if len(review['observed'])!=12 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=237:
        raise ValueError('Read actual local affine outcomes first')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))
    if tests.get('spectral_expert_residual_tests',{}).get('passed')!=7:raise ValueError('Missing contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    names=('spectral_expert_residual.py','expert_residual_gp.py','expert_kernel.py','laplace_kernel.py',
           'centered_gp.py','fit_centered_kernel.py','member_objective.py','model_common.py')
    origins={n:ROOT/n for n in names};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        target=source/n
        if target.exists() and sha(target)!=files[n]:raise ValueError('Immutable source changed')
        if not target.exists():shutil.copyfile(p,target)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=20,jobs=6,new_configurations_and_controls=2,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_19.json'),geometry_history_sha256=sha(ROOT/'REVIEW_17.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='Local affine leaves are active and exact-LP-optimal, improving constants1.09-1.57points but losingW071.67-1.89. Label separation gives mixed control gains and residual prefix selection4/0/0 with query loss. Previous warmRBF local kernels use tiny length and show fit noise/poor transfer. Replace raw local-region/RBF support with a global neural function basis posterior, not depth/count/ridge/length/seed rotations.',
        mechanism='Balanced linear Gram in current-fit supervised frozen13W07 hidden/median feature groups. Eigen-decompose current-fit Gram once, learn scalar signal/noise variance by exact Gaussian marginal likelihood, form a global nonlocal ridge posterior coefficient. RawTime feature evidence is origin control. No nearest-neighbor locality or free length scale, no arbitrary neural weights adaptation.',
        controls=['E280warm versus historical E268warmRBF shares exact FitFeatures source, fit/checkpoint manifests, feature standardization/clipping and group balancing, physical TimeOOF residual center/std, parent, seed and data/fold. Kernel class/evidence dimensionality changes, not a one-scalar optimum comparison.',
            'E281raw versus E280warm changes current-fit representation, same global linear likelihood/target/protocol. Origin contrast, not a single-neuron ablation. Both preserve Iron bitwise.'],
        fit_scope='Warm checkpoint/metadata/source hashes and ordered fit/query IDs validated by unchanged FitFeatures. No full-training deployment source. Supervised current-fit features can overfit; no unsupervised prior claim. OOF residuals are lawful but share parent-training dependencies. Current-fit means/scales and eigenbasis rebuild independently eachstage. No query inputs/labels or selection labels optimize spectrum/variance.',
        objective='Gaussian evidence for standardized physical TimeOOF residuals, one45iteration L-BFGS-B over log(signal,noise) bounds[1e-6,1000], no restart grid. Exact analytic gradient and current-fit eigenspectrum, clipped only roundoff-negative eigenvalues; effective degrees of freedom and convergence recorded. Mean posterior is not exact conditional median and assumptions do not guarantee WMAPE or uncertainty coverage.',
        training_epoch_meaning='epoch1 means one analytic evidence fit, not one neural training epoch. Selection label API accepted but ignored for covariance/objective; outer refit independently fit oncurrentfit. No query-based checkpoint/calibration/modelweight selection.',
        resource='1.8GB admission plus observedRSS and5GB reserve; features2957 and1377rowGram/eigenspectrum; eachworker1thread. Same existing daemon, no foreign processes/files/index actions.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        status='tested and frozen for dispatch after evidence publication; actual effects unknown',
        LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,complete_paper_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_20_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate freeze')
    save(dest,proposal);jobs=[]
    for i,(eid,representation) in enumerate((('E280_GlobalWarmFunctionPosterior','warm'),('E281_RawLinearEvidenceControl','raw'))):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='spectral_expert_residual.py',config=dict(representation=representation),
                root=str(ROOT),fold=fold,seed=261002,order=1900+i*3+f,source_directory=str(source),source_hash=digest,
                source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_19.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; global supervised neural feature posterior; reused development folds',
                official_scores_used_for_fit_calibration_or_reward=False)
            if representation=='warm':job.update(requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'))
            jobs.append(job)
    save(ROOT/'FROZEN_JOBS_20.json',jobs)
    print(json.dumps(dict(frozen_jobs=6,source_hash=digest,dispatched=False)))

def dispatch():
    if (ROOT/'BATCH_20_DISPATCH.json').exists():raise FileExistsError('Already dispatched')
    proposal=ROOT/'BATCH_20_PROPOSAL.json';jobs=json.loads((ROOT/'FROZEN_JOBS_20.json').read_text('utf8'))
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Authorization expired')
    for job in jobs:
        if job['proposal_sha256']!=sha(proposal):raise ValueError('Proposal changed')
        for n,d in job['source_files'].items():
            if sha(Path(job['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(job['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for job in jobs:save(ROOT/'jobs'/(job['job_id']+'.json'),job)
    save(ROOT/'BATCH_20_DISPATCH.json',dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(proposal),existing_controller_only=True))
    print(json.dumps(dict(dispatched=6,controller_action='existing daemon executes frozen jobs')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');a=p.parse_args()
    dispatch() if a.dispatch else prepare()
