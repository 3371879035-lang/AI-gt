from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_24.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=294:
        raise ValueError('Read actual quantile-PC feedback first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('constructive_cascade_tests',{}).get('passed')!=7:
        raise ValueError('Missing constructive contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('constructive_cascade.py','model_common.py')};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=25,jobs=15,new_configurations_and_controls=5,
      source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_24.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
      causal_rationale='Joint quantile states really move and energy falls, but Attention loses its exact no-inference control3/3 and matchedW07 by.337/.389/.443. Fit3.59-4.17s/query5.51-5.81s remains a gap; residual8/0/8 is near parent. Stop unchanged quantile/energy/K rotation. Earlier samefold Time-schema and log-link advantages motivate a fit-local representation prior, not a query teacher or official receipt fit.',
      mechanism='Constructive neural cascade of six shallow32hidden modules, each receives current-fit Time-schema piecewise field packets and previous module hidden activations. Start from fit-local linear response coordinate. A zero output head preserves prior prediction when new module activates; fit only the newest module to current coordinate residual for12epochs, then jointly correct all active modules against smooth physicalTime absolute error for12epochs. This is hierarchical function learning, not six independent seeds, fake time or a post-hoc extrapolation multiplier.',
      controls=[
       'E299MLPLogConstructiveCascade versus E300SameCapacityFlatLogControl has identical six-module final graph, deterministic module initial weights and144epoch ceiling. Flat activates all modules at epoch1 and uses joint physical loss throughout; constructive stages use residual warm training plus joint correction. This contrasts a learning schedule as a whole, not equal update counts for each parameter. Inner checkpoint may choose a smaller constructive prefix; report active count.',
       'E301AttentionLogConstructiveCascade versus E299MLP uses per-sample field Attention with previous hidden context token; parameter counts differ, explicit representation contrast. No row labels or query population context enters the encoder.',
       'E302PhysicalConstructiveControl versus E299 changes response coordinate/fit-local start to physical Time, retaining the same staged learning and physical corrective objective. It is not a transformation-only ablation with identical initialization.',
       'E303OOFResidualConstructiveCascade changes origin to lawful physical fitOOF residual, zero initial response, exact matched query parent. Epoch0 remains parent exactly without a median shift or float32 rounding. All arms preserve matchingW07Iron exactly.'
      ],
      fit_boundary='Current fit alone rebuilds category/input moments, piecewise knots, target center/std and linear starting coefficients. Named ten-field Time schema is an explicit historical architectural prior, not an inferred physics law or timestamp. Residual OOF training dependencies remain acknowledged. Outer query labels never enter warm residuals, representations, full correction, initial fit, selected epochs, refit or calibration; official scores archive only.',
      objective='Warm coordinate residual Huber(beta=.1 normalized units), then sqrt(physical error^2+1second^2)-1second divided by fit meanTime. This is a declared smooth approximation to L1, no exact WMAPE optimum claim. Inner exact physicalTimeMAE chooses0..144epochs/36stale and hence active prefix; refit fromscratch replays exact chosen schedule on its current fit. Log output is numericalexpclamp[-10,12]; record actual curves and any failures, never hide clipping or bad predictions.',
      diagnostic='Read phase/active-module count/physicalMAE and selected-versus-later trajectories for both stages. No PC is attached to this branch: retained Attention/jointPC opportunity does not mean relabeling ordinary residual boosting as predictive coding. Source and frozen jobs are newly authored by Codex from observed feedback, not arbitrary self-writing full Dream-RSI.',
      primary_source='https://arxiv.org/abs/2002.07971 author abstract: shallow neural weak learners with a fully corrective step. Borrow that learning idea only; custom static tabular Huber warm phases/physical L1 correction/fit-only initialization, not second-order GrowNet, dynamic learned boost rate or their full paper. No external weights/data.',
      tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
      tests_scope='Actual warm-only newest learning/frozen prefix; joint earlier-module gradient; exact flat graph/weights/capacity; Attention gradient; physical link derivative/loss; query population/schema/parent isolation; currentfit refit; exact reload; deterministic epoch schedule and owned cancellation. Engineering correctness is not predictive gain.',
      resource='Existing recovered owned daemon only;1.6GB estimate plus observedRSS,5GBreserve,worker1thread. Other AI files/processes/Gitindices untouched.',
      status='tested/frozen; dispatch after source/aggregate publication; effect unknown',LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_25_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E299_MLPLogConstructiveCascade',dict()),('E300_SameCapacityFlatLogControl',dict(training='flat')),
      ('E301_AttentionLogConstructiveCascade',dict(backbone='attention')),
      ('E302_PhysicalConstructiveControl',dict(link='physical')),
      ('E303_OOFResidualConstructiveCascade',dict(origin='residual',link='physical')))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='constructive_cascade.py',config=c,
              root=str(ROOT),fold=fold,seed=261002,order=2400+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
              parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
              feedback_sha256=sha(ROOT/'REVIEW_24.json'),proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
              exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
              claims_scope='LOCAL ONLY; constructive residual learning/correction; reused dev; not PC',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_25.json',jobs)
    print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_25_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_25.json').read_text('utf8'));proposal=ROOT/'BATCH_25_PROPOSAL.json'
    for j in jobs:
        if j['proposal_sha256']!=sha(proposal):raise ValueError('Proposal changed')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(proposal),existing_controller_only=True))
    print(json.dumps(dict(dispatched=len(jobs),controller_action='existing daemon only')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
