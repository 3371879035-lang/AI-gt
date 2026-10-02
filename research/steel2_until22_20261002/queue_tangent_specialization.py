"""Freeze latent attribution specialization and matching task-only controls."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_37.json').exists():raise ValueError('Missing feedback')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('tangent_specialization_tests',{}).get('passed')!=8:
        raise ValueError('Missing tested Jacobian/gradient/scope contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('tangent_specialization.py','partition_attention.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=38,jobs=8,source_hash=digest,
        status='tested frozen latent-attribution learning pilots; effect unknown',
        feedback_sha256=sha(ROOT/'REVIEW_37.json'),selected_policy=policy['selected_policy'],
        rationale='Observed-input jointPC actually learns reconstruction, moves both states and lowers energy, but all eight fail matching W07. PC/no-inference training effects mixed across the two reused folds; unmasked fit/query Time errors remain about5.6-7.3s. Do not rotate K/masks/reconstruction/energy weights or seeds. New hypothesis directly learns sparse nonoverlapping task representations via latent-input Jacobian supervision rather than reconstruction fidelity or Gaussian compression.',
        mechanism='From-scratch 2x256 SiLU MLP or two-block field Attention uses all21 numerical fields and fit-only nominal spout. Sixteen tanh latent units feed an additive learned normalized-log Time correction to a fixed current-fit ridge trend. Positive exponential link, physical Time L1 divided by current-fit Time std. A TANGOS-inspired penalty adds .01 mean numerical-Jacobian L1 sum and .02 mean off-diagonal absolute cosine of latent Jacobians. Eight sampled latent units and32 actual current-fit rows per minibatch approximate this penalty, with exact per-example derivatives and differentiable second-order updates. No input corruption/reconstruction or PC in this batch; Attention retains a new learning opportunity.',
        controls=['E357 latent-Jacobian-specialized MLP versus E358 same initialized MLP and exact fit batches/unit draws with no gradient penalty in objective.',
                  'E359 latent-Jacobian-specialized field Attention versus E360 same initialized task-only Attention. The controls compute attribution diagnostics but contribute zero attribution gradient.',
                  'All four have identical current-fit ridge initializer within backbone pair, physical risk, capacity and epoch selection. Gradient penalties change learning rather than fixed parameter rotation. Initialization itself is not a learned basis or champion gain.'],
        historical_difference='Earlier AGOP accumulates output gradients to relearn an input kernel metric; this penalizes per-example hidden-unit Jacobians inside neural optimization. Earlier VIB constrains stochastic latent distribution; reconstructionPC constrains observation decoding; neither directly trains latent gradient specialization/cosine diversity. No claim complete paper implementation, locally orthogonal physical mechanisms or arbitrary autonomous source rewriting.',
        architecture_ideas_only=['https://arxiv.org/abs/2303.05506','https://arxiv.org/html/2303.05506v1','https://github.com/alanjeffares/TANGOS'],
        paper_attribution='Jeffares et al., ICLR2023, specialization L1 and absolute-cosine latent attributions. Independently written custom physical-risk adaptation with nominal derivatives excluded and bounded row/unit subsampling. No external datasets, pretrained weights, source code downloads or execution.',
        external_code_weights_data_downloaded=False,
        fit_boundary='Current-fit input preprocessing/category dictionary/logtarget centers/scales/ridge trend/physical risk/attribution rows/labels only. Outer fixed refit rebuilds every statistic and initializer on its own fit. Inner TimeMAE checkpoint including0, not outer query or official score. Nominal onehot block used in task, excluded from continuous-feature derivatives. No warm deployment teacher/OOF calibration/labels in memory or query gradients. Deployed Iron exact matching parent; parent Time unused for learning.',
        diagnostics='Actual latent numerical-Jacobian L1, pair cosine, gradient norm, top3 attribution fraction and head norm measure specialization and possible scaling compensation; do not infer generalization solely from smaller penalty. Physical fit/query gap and matching task-only controls decide. No K-step ablation claimed because no inference in this batch. No unchanged penalty/seed/unit/count grid follows a clear negative; existing dev0/dev1 reused, not unseen worlds or untouched confirmation.',
        tests_passed=8,tests_seconds=1.913,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        engineering='Exact orthogonal/parallel attribution penalties, zero-Jacobian finite backward, per-example numeric-only analytic Jacobian, second-order weight gradcheck, actual MLP/Attention latent/head gradients and learning, matching initialized task-only control, query/parent isolation, bitwise reload, inner-label fit trajectory isolation/current-fit refit, nominal label renaming/zero initializer, budget/cancellation. Engineering success is not accuracy.',
        resource='Eight priority pilots four arms x two existing folds; same verified daemon, dynamic1.8GB estimate/actualRSS/worker1thread/reserve5GB/CPUheadroom. OtherAI files/processes untouched.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_38_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=(('E357_TangentSpecialized_MLP',{}),
          ('E358_TangentMLP_TaskOnly',{'regularize':False}),
          ('E359_TangentSpecialized_Attention',{'backbone':'attention'}),
          ('E360_TangentAttention_TaskOnly',{'backbone':'attention','regularize':False}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='tangent_specialization.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-3800+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_37.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/latent-attribution supervised learning/two reused folds;not confirmed/fullDream',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_38.json',jobs);print(json.dumps(dict(frozen_jobs=8,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_38_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Expired authorization')
    jobs=json.loads((ROOT/'FROZEN_JOBS_38.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_38_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(ROOT/'BATCH_38_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=8,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
