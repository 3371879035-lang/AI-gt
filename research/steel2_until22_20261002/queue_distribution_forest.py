from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_20.json').read_text('utf8'))
    if len(review['observed'])!=6 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=243:
        raise ValueError('Read actual converged spectral outcomes first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('distribution_forest_tests',{}).get('passed')!=7:
        raise ValueError('Missing engineering contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('distribution_forest.py','model_common.py')}
    origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=21,jobs=12,new_configurations_and_controls=4,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_20.json'),earlier_leaf_history_sha256=sha(ROOT/'REVIEW_19.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='Warm/raw global Gaussian residual covariance converges but suppresses signal to1e-6: effective df about.001, sample-dependent motion below4.5e-5s, two query-fold losses. Local affine rawTime regions also underfit direct targets. Change origin, supervised splitting objective, field representation and distribution aggregation rather than relaxing covariance bounds, rotating noise or growing the same affine forest.',
        mechanism='From-scratch full official row-field forest: each tree fits31 current-fit cumulative Time indicators, scaled by sqrt(integration interval width), shared splits approximately minimizing a discretized integrated Brier/CDF squared risk. Keep every current-fit leaf response and average leaf membership distributions before taking their lower .5-quantile. This is a mixture CDF median, not an average of point predictions or of per-tree medians.',
        controls=['E282CDFmedian versus E283CDFmean: identical fit subsets/tree random states and CDF splits before inner prefix selection; readout statistic alone differs. Selected prefix can differ legitimately, retain actual settings.',
            'E284point-split median versus E282CDF-split median: same full row representation/subsampling/tree budget and distribution readout, scalar squared target partition criterion replaces cumulative multivariate criterion. Tree paths differ, not identical partitions.',
            'E285CDFresidual median versus E282direct: current-fit lawful W07OOF residual target instead of physical Time target. Thresholds/memory/splits all rebuilt; same deployment parent required only in residual readout. Origin contrast, not independent world.'],
        objective='31 quantile-derived current-fit thresholds, interval-weighted binary cumulative squared split risk. Four arms use32 max trees,.8 sampling without replacement,minleaf12 and random sqrt feature subset. Inner physicalTimeMAE chooses prefix0..32; no hyperparameter grid. Query targets never choose prefix. Median readout matches empirical L1 optimum but does not guarantee competition gain.',
        scope='Only current-fit labels and inputs define thresholds, category levels, moments, splits, sampled leaf membership and empirical response bank. All21 numeric fields plus nominalspout; no fictitious sequence, external data/weights or official receipts. Training bank readout removes each fit row own label but split structure still saw labels: not honest/OOB-independent fit accuracy. Fullfit empirical memory kept local in model.pt, never published.',
        source_inspiration='https://www.jmlr.org/papers/v7/meinshausen06a.html and https://jmlr.org/papers/volume7/meinshausen06a/meinshausen06a.pdf, primary QRF source read. Borrowed fit-leaf empirical distribution weights. Added discretizedCDF split criterion/sampling/inner prefix are custom; no paper exact replication, consistency proof or uncertainty coverage claim.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        resource='1.1GB admission plus observedRSS/5GB reserve, everyworker1thread. Existing daemon, no foreign files/process/Git actions.',
        status='tested frozen; dispatch after publication; actual predictive effects unknown',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_21_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E282_CDFForestMixtureMedian',dict()),('E283_SameCDFMeanReadoutControl',dict(output_statistic='mean')),
          ('E284_PointSplitMixtureMedianControl',dict(split_objective='point')),
          ('E285_CDFForestOOFResidual',dict(origin='residual')))
    for i,(eid,config) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='distribution_forest.py',config=config,
                root=str(ROOT),fold=fold,seed=261002,order=2000+i*3+j,source_directory=str(source),source_hash=digest,
                source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_20.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; custom distributional partitions; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_21.json',jobs);print(json.dumps(dict(frozen_jobs=12,source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_21_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Dispatch authorization expired')
    proposal=ROOT/'BATCH_21_PROPOSAL.json';jobs=json.loads((ROOT/'FROZEN_JOBS_21.json').read_text('utf8'))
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
