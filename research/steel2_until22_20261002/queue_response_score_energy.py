"""Tested source freeze, review-linked proposal, separate existing-daemon dispatch."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_22.json').read_text('utf8'))
    if len(review['observed'])!=12 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=267:
        raise ValueError('Review all actual ratio evidence first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('response_score_energy_tests',{}).get('passed')!=7:
        raise ValueError('Missing energy contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('response_score_energy.py','model_common.py')}
    origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=23,jobs=12,new_configurations_and_controls=4,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_22.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='Direct rational/arithmetic fit remains7.18-7.45s and query8.22-8.83s; direct denominator effect mixed, residual prefix0/0/0. Surrogate reweighting stalls after1/2acceptedsteps despite valid LPs. Earlier quadratic latent agreement lowers energy without accuracy and fixed histogram shape fails to beat W07. Change both response-energy representation and supervision: continuous bounded Fourier potential with Gaussian tails, trained through response score and curvature rather than regression/decoder consistency or fixed response bins.',
        mechanism='Current-fit field tokens feed Attention or MLP, producing Time conditional location, scale(.2..3) and16bounded(.5tanh) response Fourier coefficients at8frequencies(.5..4). E(X,t)=.5u^2+sum(a*cos(fu)+b*sin(fu)), u=(normalizedTime-location)/scale. Gaussian tails ensure normalizability, while the learned response potential can express asymmetry and multiple modes. No target contexts or response-label memory.',
        controls=[
            'E290Attention nonlinear energy versus E291Attention quadratic Gaussian energy: same initialized parameters/head size/random stream/fit transforms/score loss. Set Fourier coefficients exactlyzero in control; response shape has different parameter gradients after learning. Both integrate a density median, not mean/mode.',
            'E292MLP nonlinear energy versus E290Attention nonlinear energy: same response objective/potential; different representation and parameter counts explicitly, not a matched single-parameter ablation.',
            'E293Attention lawful physicalTimeOOFresidual energy versus E290direct: changes modeling origin. All four arms preserve exact local W07Iron. No older deployment weights or query teacher used.'
        ],
        objective='Conditional scalar Hyvarinen score matching: fit average[.5(dE/dt)^2-d2E/dt2] in current-fit normalized target units. Analytic sine/cosine derivatives retain model gradients. No query labels or artificial-noise labels, likelihood normalizer, L1 auxiliary, wrong-label clamping, or RL. Bounded coefficients/scale plus AdamW/gradientclip; finite-sample derivative fitting can overfit and is not proof of optimality, calibration or WMAPE gain.',
        inference='Deploy median of piecewise-linear quadrature approximation to exp(-E):401u nodes over[-10,10], trapezoidalCDF plus exact within-segment area inversion. Finite truncation/discretization is explicit, not exact continuous posterior. Record conditional scale/coefficient activation/median-location movement and conservative Gaussian-tail bound. Separate K0/K1/K3 response-mode energy descent in fit curve diagnostics; mode steps are not deployment or medians, no outer-step choice, and not full joint predictive coding.',
        prefix='Internal physicalTimeMAE chooses epoch0..180 with25stale patience. Outer current-fit refit rebuilds preprocessing, targetmedian/std and from-scratch weights for exact selectedepochs. Fixed inner recipe/source/seed261002, all devfolds reused, no freshworld/untouched-confirm claim.',
        source_inspiration='Primary paper https://www.jmlr.org/papers/volume6/hyvarinen05a/hyvarinen05a.pdf, score and curvature objective. Custom conditional tabular parameterization and numerical median readout, not paper reproduction; regularity/consistency assumptions not asserted for official data. Author Vincent PDF was access-denied; no denoising-paper reproduction claim. No external package data/weights.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        resource='1.5GB admission plus observedRSS/5GBreserve, everyworker1thread including BLAS; same existing daemon and no foreign process/file/Git mutation.',
        status='tested/frozen; dispatch only after aggregate publication; predictive effect unknown',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,full_joint_predictive_coding=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_23_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E290_AttentionConditionalScoreEnergy',dict()),
          ('E291_AttentionQuadraticEnergyControl',dict(shape='quadratic')),
          ('E292_MLPConditionalScoreEnergyControl',dict(backbone='mlp')),
          ('E293_AttentionOOFResidualScoreEnergy',dict(origin='residual')))
    for i,(eid,config) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='response_score_energy.py',config=config,
                root=str(ROOT),fold=fold,seed=261002,order=2200+i*3+j,source_directory=str(source),source_hash=digest,
                source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_22.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; conditional response score energy; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_23.json',jobs)
    print(json.dumps(dict(frozen_jobs=12,source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_23_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Dispatch authorization expired')
    proposal=ROOT/'BATCH_23_PROPOSAL.json';jobs=json.loads((ROOT/'FROZEN_JOBS_23.json').read_text('utf8'))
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
