"""Freeze actual observed-input joint-state PC and same-initialization controls."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_36.json').exists():raise ValueError('Missing feedback')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('observation_clamped_pc_tests',{}).get('passed')!=8:
        raise ValueError('Missing tested observation/gradient/scope contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('observation_clamped_pc.py','partition_attention.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=37,jobs=8,source_hash=digest,
        status='tested frozen new observation-constrained inference pilots; effect unknown',
        feedback_sha256=sha(ROOT/'REVIEW_36.json'),selected_policy=policy['selected_policy'],
        rationale='Fit-only product supervision actually changes Time outputs but loses its detached-Time control by .021694/.062208 local points; all six fail W07. Prior response-only PC lowers self-agreement energy without reliable query accuracy. Retire unchanged auxiliary weights/seeds. New hypothesis: constrain joint states by errors predicting real observed input fields, rather than only agreement between response/inverse heads.',
        mechanism='Independent MLP or field Attention encodes nine declared numerical Time fields plus fit-only nominal spout into eight latent coordinates. Decoder predicts the nine observed numerical inputs; separate head predicts positive log-linked Time. Independent latent z and response t states minimize anchor distance, observed input prediction error and t-head(z) error with three backtracked differentiable steps. Actual query features are clamped observations, query labels never enter inference. All weights train jointly through inference using current-fit physical Time L1 plus .05 fit-input reconstruction and .01 free-state energy. Whole-field 25percent numeric masking only during fit is internal corruption; categories kept nominal. At query all actual numerical inputs are observed, parameters never updated.',
        controls=['E353 independent MLP with observed-input jointPC, E354 same initialization/objective/corruption but no inference during fitting/deployment.',
                  'E355 field Attention with observed-input jointPC, E356 same initialized Attention no-inference control.',
                  'All four have decoder reconstruction supervision, isolating inference rather than whether decoder exists. Same checkpoint K0/K1/K3 are diagnostics, never query-selected. Neither no-inference trained control nor its diagnostic PC is a matched PC-trained checkpoint.'],
        historical_difference='Old masked_context pretrains inputs then freezes encoder/retrieval; decoder does not constrain query inference. Old label-clamped/VIB/quantile response-energy mechanisms have no observed feature decoder in state energy. This mechanism trains observation decoding and Time jointly and retains real input errors at query inference. It uses backpropagation through finite inference, not the complete local-weight update learning rule of either cited paper.',
        architecture_ideas_only=[
            'https://www.nature.com/articles/nn0199_79',
            'https://www.mrcbndu.ox.ac.uk/sites/default/files/pdf_files/Whittington%20Bogacz%202017_Neural%20Comput.pdf',
            'https://github.com/Bogacz-Group/PredictiveCoding'],
        external_code_weights_data_downloaded=False,
        fit_boundary='Current-fit preprocessing/schema/log center/log scale/physical scale/labels and corrupted current-fit inputs only; outer fixed refit rebuilds all statistics on its fit. Inner TimeMAE chooses checkpoint including epoch0. No query labels used in gradient, memory, teacher, epoch or calibration; no parent Time for learning, unchanged deployed Iron parent, official scores archive only. Input fields are not invented times or new external examples.',
        diagnostics='Observed feature reconstruction, free energies, independent latent/response motion, actual encoder/decoder/Attention gradients, physical Time fit/query gap, same initialized PC/no-PC contrasts and same-checkpoint steps. Energy descent alone is not accuracy. If matched controls and parent lose, do not repeat K/weights/masks/seeds of unchanged recipe. Existing dev0/dev1 are reused folds, not independent worlds or untouched confirmation.',
        tests_passed=8,tests_seconds=1.630,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        engineering='Finite-difference independent partial state Jacobian; observed input changes inference while masked inputs do not; energy descent and both-state motion; actual decoder/head/MLP/Attention supervised gradients; same initialized inference control/learning; query and parent isolation; bitwise reload all diagnostic steps; inner-label fit trajectory isolation/refit; nominal mask semantics/budget/cancel. Accuracy unknown.',
        resource='Eight priority pilots four arms x two existing folds; existing verified daemon only, dynamic1.8GB estimate and actual RSS/worker1thread/reserve5GB/CPUheadroom. No other AI changes or new daemon.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_37_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=(('E353_ObservationJointPC_MLP',{}),
          ('E354_ObservationMLP_NoInference',{'use_pc':False}),
          ('E355_ObservationJointPC_Attention',{'backbone':'attention'}),
          ('E356_ObservationAttention_NoInference',{'backbone':'attention','use_pc':False}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='observation_clamped_pc.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-3700+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_36.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/observation-constrained jointPC/two reused folds;not confirmed/fullDream',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_37.json',jobs);print(json.dumps(dict(frozen_jobs=8,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_37_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Expired authorization')
    jobs=json.loads((ROOT/'FROZEN_JOBS_37.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_37_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(ROOT/'BATCH_37_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=8,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
