from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_21.json').read_text('utf8'))
    if len(review['observed'])!=12 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=255:
        raise ValueError('Review actual distribution forest evidence first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('rational_equation_tests',{}).get('passed')!=7:
        raise ValueError('Missing equation contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('rational_equation.py','model_common.py')}
    origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=22,jobs=12,new_configurations_and_controls=4,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_21.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='Distributional mixture medians help their same-CDF mean control3/3 but direct fit still9.3-9.8s and query11.4-12.6s, far belowW07. CDF split criterion is mixed versus scalar-split median; residualCDF selects0/0/0. Previous global residual evidence suppresses covariance amplitude. Change to global implicit ratios and arithmetic feature couplings; not deeper/more trees, new quantile grids, covariance bounds or another failed seed.',
        mechanism='Static normalized Time N(X)/D(X), degree2 numeric polynomial plus nominalspout main effects and numeric-spout products in numerator. D=1+B(X)delta uses centered current-fit linear numeric/nominal fields. Response times denominator-field terms create an implicit sparse equation. Learn coefficients by exact weightedLAD LP with bounded positive current-fit denominator, then backtrack using true current-fit ratioL1 plus coefficient sparsity. No fictitious dynamics or time derivative.',
        controls=['E286direct learned denominator versus E287direct denominator fixed1: same features/normalized target/current-fit/sparsity, ratio structure changes to exact convex polynomialLAD. Fixed control solvesonce, ratio has atmost12 accepted/rejected reweighted steps. Different optimizer path is explicit, not hidden.',
            'E288physicalOOF residual learned denominator versus E289residual fixed1: same rational/polynomial structural control around lawful parent. E286versusE288 is origin/target contrast, not one-scalar ablation or an independent world. AllIron columns are exact matchingW07.'],
        objective='Normalize current-fit physicalTime or physicalOOFresidual by median/std. Solve min mean |target*(1+Bdelta)-Phibeta|/Dprevious + .01*(L1 nonintercept numerator+L1 denominator). Current-fit .5<=D<=2 constraints; centeredB fixesmeanD1 and prevents zero-denominator degeneracy. ExactHiGHS optimal/status/residual<=1e-6 required,threads1. Ratio objective nonconvex overall: atmost25halving checks accept only nonincreasing true current-fit ratioL1+.01sparsity. No global optimum claim.',
        prefix='Internal physicalTimeMAE selects0..12 equation steps (0..1 fixed control), independent outerfit reconstructs moments/features/support/coefficients for exact frozen count. Query labels never LP/backtracking/teacher/refit/epoch/calibration. Seed not used for deterministic LP; reusedfolds are not freshworlds.',
        domain='Numerical/nominal input moments and degree2 product normalization rebuilt current-fit. Denominator uses uniform .5..2 clip for prediction outside fit-domain, part of declared algorithm, no perrow hand changes. Source has no fit response bank or external data/weights. Ratios are static model hypotheses, not known physical laws, synthetic oracle or equation recovered from testlabels.',
        source_inspiration='Primary authors abstract https://arxiv.org/abs/2004.02322 establishes implicit sparse rational identification concept. This implementation is custom static weighted-LAD/reweighted-ratio optimization, not SINDy-PI STLSQ, dynamical identification or paper reproduction; no package/data/weights imported.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        resource='1.3GB admission plus observedRSS/5GBreserve, everyworker1thread includingHiGHS. Same daemon, no foreign process/files/Gitactions.',
        status='tested frozen; dispatch after publication; predictive effect unknown',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_22_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E286_StaticRationalTimeEquation',dict()),('E287_PolynomialLADControl',dict(denominator='fixed')),
          ('E288_RationalOOFResidualEquation',dict(origin='residual')),
          ('E289_ResidualPolynomialLADControl',dict(origin='residual',denominator='fixed')))
    for i,(eid,config) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='rational_equation.py',config=config,
                root=str(ROOT),fold=fold,seed=261002,order=2100+i*3+j,source_directory=str(source),source_hash=digest,
                source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_21.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; custom static sparse ratio equation; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_22.json',jobs);print(json.dumps(dict(frozen_jobs=12,source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_22_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Dispatch authorization expired')
    proposal=ROOT/'BATCH_22_PROPOSAL.json';jobs=json.loads((ROOT/'FROZEN_JOBS_22.json').read_text('utf8'))
    for job in jobs:
        if job['proposal_sha256']!=sha(proposal):raise ValueError('Proposal changed')
        for n,d in job['source_files'].items():
            if sha(Path(job['source_directory'])/n)!=d:raise ValueError('Frozen code changed')
        if (ROOT/'jobs'/(job['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for job in jobs:save(ROOT/'jobs'/(job['job_id']+'.json'),job)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(proposal),existing_controller_only=True))
    print(json.dumps(dict(dispatched=12,controller_action='existing daemon executes frozen jobs')))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dispatch',action='store_true')
    dispatch() if parser.parse_args().dispatch else prepare()
