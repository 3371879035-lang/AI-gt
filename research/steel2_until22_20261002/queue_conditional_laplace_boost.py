"""Freeze a conditional observation-model change after actual negative feedback."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    review=json.loads((ROOT/'REVIEW_17.json').read_text('utf8'))
    if len(review['observed'])!=12 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=213:
        raise ValueError('Actual complete feedback required')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))
    if tests.get('conditional_laplace_boost_tests',{}).get('passed')!=7:raise ValueError('Missing contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    files={n:sha(ROOT/n) for n in ('conditional_laplace_boost.py','model_common.py')}
    files['experiment_worker.py']=sha(ROOT/'warm_worker_template.py')
    source_hash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/source_hash[:20];source.mkdir(parents=True,exist_ok=True)
    for n,d in files.items():
        p=ROOT/('warm_worker_template.py' if n=='experiment_worker.py' else n);out=source/n
        if out.exists() and sha(out)!=d:raise ValueError('Immutable source changed')
        if not out.exists():shutil.copyfile(p,out)
    arms=[
        ('E272_ConditionalLaplaceNaturalResidual',dict(origin='residual',gradient='natural',learn_scale=True)),
        ('E273_ConditionalLaplaceEuclideanControl',dict(origin='residual',gradient='euclidean',learn_scale=True)),
        ('E274_FixedScaleLocationBoostControl',dict(origin='residual',gradient='natural',learn_scale=False)),
        ('E275_IndependentConditionalLaplaceTime',dict(origin='direct',gradient='natural',learn_scale=True))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=18,jobs=12,configurations_and_controls=4,
        source_hash=source_hash,feedback_sha256=sha(ROOT/'REVIEW_17.json'),earlier_review_sha256=sha(ROOT/'REVIEW_16E.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        mechanism='Jointly learn input-dependent Laplace median and log-scale using successive CART regions and analytic Fisher-natural gradients. Changes the observation model, fitting dynamics and representation from fixed-noise GP residual geometry. Adds independent direct Time origin, with parent Iron exact in all arms.',
        causal_rationale='All four batch17 arms have tiny dev0/dev1 gains and larger dev2 losses. High-dimensional warm residual covariance fits very low in-sample error but weak query transfer; Gaussian vs LAD does not fix it. Retire unchanged local geometry instead of shortening/lengthening kernels or choosing favorable seeds. Learn conditional scale together with median, and test whether natural-gradient conditioning or heteroscedastic model changes transfer.',
        exact_controls=['E272/E273 differ only Fisher-natural vs Euclidean gradient; same Laplace NLL, CART budget, Time fields, OOF residual target, fit-only line search and inner MAE selection.',
            'E272/E274 differ only learned conditional log-scale versus a fixed fit-only scale; the fixed arm is location-only boosting, not a new probabilistic claim.',
            'E272/E275 differ residual vs direct Time origin, each current fit target center/scale rebuilt. Origin comparison not one-neuron ablation. Iron always equals legal local parent.'],
        training='Laplace NLL on standardized physical Time or physical OOF residual. Fisher diag(1/b^2,1) in(location,logb). Two depth3,minleaf32 CART fits per iteration; fixed160 iteration maximum, learning_rate .05; up to24 fit-only halving steps to avoid NLL increase. Fixed scale arm fits only location. logb bounded[-4,4] for numerical domain, no bound sweep.',
        selection='Inner selection Time physical MAE chooses0..160 stages; no query targets or official receipt. Outer refit uses exact chosen stage count and rebuilds all fit-only target moments/preprocessing/trees. No stop by outer score, no output shift/amplitude tuning.',
        qualification='Laplace NLL optimizes a conditional distribution under a parametric assumption and need not optimize WMAPE. Median selection aligns with absolute error. Scale is uncalibrated model output, not a guarantee of uncertainty coverage. No GP, pretrained weights, PC, RL, outside data or downloads. Prior Attention/PC/T2 opportunities retained without relabeling this family as those mechanisms.',
        primary_source='https://proceedings.mlr.press/v119/duan20a.html',
        attribution='NGBoost general multiparameter distributional boosting/natural-gradient architecture; custom explicit Laplace-CART implementation with fit-only backtracking and fixed budget, not full official package replication.',
        metadata_boundary='Old batch17 MAP log-units annotation is invalid for its physical residual inputs; REVIEW17 preserves correction and frozen evidence. This new source logs explicit physical target/residual NLL units.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),resource='1.1GB admission plus observedRSS and5GB reserve, eachworker1thread. Existing daemon only; no otherAI/file/index actions.',
        status='tested and frozen; actual predictive benefit unknown',LOCAL_ONLY=True,reused_dev=True,
        official_scores_used_for_fit_calibration_reward=False,code_designed_by_Codex=True,complete_paper_Dream_RSI_RRSI=False)
    dest=ROOT/'BATCH_18_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal)
    for i,(eid,cfg) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='conditional_laplace_boost.py',config=cfg,
                root=str(ROOT),fold=fold,seed=261002,order=1700+i*3+f,source_directory=str(source),
                source_hash=source_hash,source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),
                protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_17.json'),proposal_sha256=sha(dest),
                created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],
                protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCAL ONLY; conditional observation and natural-gradient structure; reused development folds',
                official_scores_used_for_fit_calibration_or_reward=False)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate job')
            save(path,job)
    print(json.dumps(dict(jobs=12,source_hash=source_hash,status=proposal['status'])))

if __name__=='__main__':main()
