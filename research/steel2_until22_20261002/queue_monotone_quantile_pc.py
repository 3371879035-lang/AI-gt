from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_23.json').read_text('utf8'))
    if len(review['observed'])!=12 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=279:
        raise ValueError('Read actual score-energy evidence first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('monotone_quantile_pc_tests',{}).get('passed')!=7:
        raise ValueError('Missing ordered-PC contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('monotone_quantile_pc.py','model_common.py')}
    origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=24,jobs=15,new_configurations_and_controls=5,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_23.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='Attention response-score energy activates shape but loses exact quadratic response control. Derivative objective improves sharply while median MAE stalls/worsens; learned modes descend but are not deployment medians. Residual selects3/4/1 with negative2/3. Change supervised states from response curvature to nine ordered quantiles and actual latent/quantile joint inference; do not rotate Fourier frequencies/scale/steps/seeds.',
        mechanism='Encoder fieldAttention or MLP anchors32latent units. A direct readout and a distinct tanh16hidden decoder each output median plus8positive softplus increments; this guarantees ordered tau=.1..9 states. Fit-label pinball loss explicitly supervises all quantiles, with tau=.5 as Time output. Decoder is nonlinear so independent readout/decoder learning is not a duplicated linear head that stays an inactive symmetry.',
        joint_PC='Free label-free energy=.5mean(z-anchor)^2+.5mean(q-decoder(z))^2. Analytic decoder Jacobian gives partial gradients with z,q treated as independent states; unrolled updates preserve training gradients through explicit algebra. Both z and q move, dimension-preconditioned .2step with atmost16halving backtracking perrow, three fixed steps. q remains an ordered convex blend of ordered readout/currentdecoder, while z is genuinely corrected. Per-row energy nonincrease tolerance1e-8, not an optimality or accuracy guarantee.',
        controls=[
            'E294Attention orderedQuantileJointPC versus E295same initialized no-inference control: same parameters,9states,quantile supervision and initial/final losses; control fixessteps0, retains learned decoder consistency energy. This isolates iterative inference, not all decoder learning.',
            'E294 versus E296AttentionMedianSupervisionControl: same initialized states/decoder/PC3, but only median pinball is supervised. Other response states still participate in consistency energy; not an otherwise unrelated single-output network.',
            'E297MLPQuantileJointPC versus E294Attention: different feature encoder/parameter count, same decoder/ordered response representation/pinball/PC. Explicit representation contrast, not a matched one-scalar ablation.',
            'E298AttentionOOFResidualQuantilePC versus E294direct: changes target/modeling origin using lawful fitOOF/currentqueryparent. All five arms preserve exact matched W07Iron; no full-data deployment teacher.'
        ],
        objective='Current-fit normalized physicalTime or physicalOOF residual. Average nine pinball losses (or median-only control) +.2same loss on initial readout +.01final jointenergy. No derivative-density loss, fake responses, artificial sequence, label-bearing query contexts, NLL tail coverage or RL. Inner physicalTimeMAE chooses epoch0..180/25stale, fixedPC3 or0; not outerK selection.',
        refit='Rebuild current-fit input/category moments, Time median/std and nine empirical-quantile head initialization for eachstage. Fromscratch weights with exact internal selectedepochs. Query labels never decoder/energy/teacher/refit/memory/epoch/calibration; official scores onlyarchive. Reuseddev/seed are not independentworlds or untouchedconfirmation.',
        diagnostic='Worker records samecheckpointK0/K1/K3 actual predictions/energy/movement, onlydiagnostic. Curves include latent/quantile motion, energytrajectory, pinball, physicalMAE and minimumquantilegap. Energyagreement/noncrossing/empiricaltargetquantiles do not prove calibration or generalization.',
        source_inspiration='Primary authors abstract https://arxiv.org/abs/2111.06581 on incremental noncrossing quantile functions. Borrow positiveincrement representation only. Custom static tabular ninelevel pinball and jointPC, not their timeseries/sequence/CRPS tail extrapolation or complete paper. No external weights/data or RL.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        resource='1.5GB admission plus observedRSS/5GBreserve, eachworker1thread, same verified existingdaemon; no foreign files/processes/Gitindex/HEAD changed.',
        status='tested/frozen; dispatch after aggregate publication; effect unknown',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_24_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E294_AttentionOrderedQuantileJointPC',dict()),
          ('E295_OrderedQuantileNoInferenceControl',dict(steps=0)),
          ('E296_AttentionMedianSupervisionControl',dict(objective='median')),
          ('E297_MLPOrderedQuantileJointPC',dict(backbone='mlp')),
          ('E298_AttentionOOFResidualQuantilePC',dict(origin='residual')))
    for i,(eid,config) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='monotone_quantile_pc.py',config=config,
                root=str(ROOT),fold=fold,seed=261002,order=2300+i*3+j,source_directory=str(source),source_hash=digest,
                source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_23.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; ordered latent/quantilePC; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_24.json',jobs)
    print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_24_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Dispatch authorization expired')
    proposal=ROOT/'BATCH_24_PROPOSAL.json';jobs=json.loads((ROOT/'FROZEN_JOBS_24.json').read_text('utf8'))
    for job in jobs:
        if job['proposal_sha256']!=sha(proposal):raise ValueError('Proposal changed')
        for n,d in job['source_files'].items():
            if sha(Path(job['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(job['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for job in jobs:save(ROOT/'jobs'/(job['job_id']+'.json'),job)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(proposal),existing_controller_only=True))
    print(json.dumps(dict(dispatched=len(jobs),controller_action='existing daemon only')))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dispatch',action='store_true')
    dispatch() if parser.parse_args().dispatch else prepare()
