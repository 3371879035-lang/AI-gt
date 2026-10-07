"""Freeze tested whole-field structural selection, then dispatch once."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not all((ROOT/n).exists() for n in ['REVIEW_38A.json','REVIEW_38B.json']):raise ValueError('Missing actual feedback')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['field_presence_learning_tests']
    if tests['passed']!=7 or tests['source_sha256']!=sha(ROOT/'field_presence_learning.py') or tests['tests_sha256']!=sha(ROOT/'test_field_presence_learning.py'):
        raise ValueError('Current source lacks bound contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ['field_presence_learning.py','tangent_specialization.py','partition_attention.py','model_common.py']}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=39,jobs=10,source_hash=digest,
        status='tested frozen whole-field structural learning pilots; accuracy unknown',
        feedback_sha256={n:sha(ROOT/n) for n in ['REVIEW_38A.json','REVIEW_38B.json']},selected_policy=policy['selected_policy'],
        rationale='Latent specialization actually changes gradients; MLP beats its task-only control slightly but W07 losses remain.65-.77point. Attention specialization collapses learning near11s ridge initialization while task-only fits4.25-4.83s. Avoid another penalty/width/unit/seed sweep. Learn actual input presence rather than shrink hidden derivatives, and remove direct encoder regularization and an ungated trend bypass.',
        mechanism='All21 numerical inputs plus one nominal-spout group have22 hard-concrete gates. Whole numerical coordinates and the entire category-onehot/unknown block share a field gate. Fit draws one stochastic22-gate structural mask per minibatch, shared among its actual fit examples; sigmoid(logit(uniform)+location divided bytemperature2/3), stretched[-.1,1.1], clipped[0,1]. Learn locations jointly with a two-layer256SiLU MLP or two-blockwidth32 fieldAttention/16tanh readout. Positive Time exponential uses current-fit log-median/std, no ridge or ungated residual bypass. PhysicalTimeL1/current-fitstd plus.003 times expected number of present fields; locationlr.01,bodylr.001 and ordinarybodyweightdecay. Deterministic clippedsigmoid gate estimator at inference, not stochastic query adaptation or gate probability.',
        controls=['E361 learned-field MLP versus E362 sameinitialized body/location, identical fit permutations/uniformdraws and fixed stochastic gates; separates learned field mechanism from generic masking. E363 fully-open MLP also consumes identical draws, separating masking from ordinary task learning.',
                  'E364 learned-field Attention versus E365 sameinitialized fully-open Attention. Initial body and zero-taskhead exact; gate differences change inputs/objective, not capacity or label scope. No attribution penalty on body or reconstruction.'],
        primary_sources=['https://arxiv.org/abs/1712.01312','https://arxiv.org/html/1712.01312v2','https://github.com/AMLab-Amsterdam/L0_regularization'],
        attribution='Louizos/Welling/Kingma ICLR2018 hard-concrete reparameterization Eq10-13 and group sparsity idea. Independently written physical Time whole-field cost adaptation; not paper weights, benchmark datasets, full reproduction or source download/execution.',
        no_external_code_execution_weights_data=True,
        historical_difference='Earlier empirical-Bayes ARD learns relevance of fixed polynomial bases; earlier MI ranks fields before fixed feature masking. This jointly learns global whole-field stochastic structural presence under nonlinear physical Time risk. Earlier hiddenJacobian/VIB/PC constrain latent derivatives/distribution/reconstruction, not exact field removal. Body code reuse is declared; mechanism changes input computational graph, not a pretrained model.',
        data_boundary='Only actual current-fit official rows/Time labels supply loss/location/body/statistics/nominal dictionary. No synthetic rows or times created, masking is a training mechanism. Current-fit observed Iron labels do not superviseTime. Epoch0 fit log-median is its own constant predictor, never champion. Inner selectionTimeMAE only; fixed outer refit rebuilds every statistic/location/body fromscratch. ParentTime unused; deployedIron exact parent. No query targets, full deploymentteacher, officialscores, testcalibration or rowedit.',
        diagnostics='Expected active-field count, actual deterministic zeros/ones, perfield locations/probabilities/estimators and sampled zero count; fit physical risk/query gap/same-recipe parent/control. Small presence count alone is not accuracy, causal feature discovery or computational speedup. NoK-step/PC evidence for this mechanism.',
        tests=tests,engineering_only=True,
        resource='10 priority pilots5arms x2reusedfolds; existing verified daemon only,1.5GB futurepeak plus measuredRSS,1thread,5GB reserve/CPUheadroom; otherAI processes/files unaffected.',
        stop_rule='Clear negative changes representation/learning/origin; no unchanged field-cost/temperature/mask/seed grid. Two dev partitions already repeatedly used, not independent worlds or unseen confirmation.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_39_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=[('E361_LearnedFieldPresence_MLP',{}),('E362_FrozenStochasticFields_MLP',{'gate_mode':'frozen'}),
          ('E363_OpenFields_MLP',{'gate_mode':'open'}),('E364_LearnedFieldPresence_Attention',{'backbone':'attention'}),
          ('E365_OpenFields_Attention',{'backbone':'attention','gate_mode':'open'})]
    for i,(eid,c) in enumerate(arms):
        for j,f in enumerate(['dev0','dev1']):
            pd=ROOT/'data/parents_w07'/f;meta=json.loads((pd/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+f,experiment_id=eid,module='field_presence_learning.py',config=c,
                root=str(ROOT),fold=f,seed=261002,order=-3900+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(pd/'predictions.npz'),parent_metadata_sha256=sha(pd/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_38B.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/whole-field structure learning/two reused folds; not full paper/autonomous source/Dream',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_39.json',jobs);print(json.dumps(dict(frozen_jobs=10,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_39_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired authorization')
    jobs=json.loads((ROOT/'FROZEN_JOBS_39.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_39_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(ROOT/'BATCH_39_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=10,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
