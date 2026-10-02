"""Freeze learned expert geometry and physical OOF-residual inference controls."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_16B.json').read_text('utf8'))
    if len(review['observed'])!=1 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))<197:
        raise ValueError('Read actual new MAP traces first')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))
    if tests.get('expert_residual_gp_tests',{}).get('passed')!=7:raise ValueError('New contracts missing')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    names=('expert_residual_gp.py','expert_kernel.py','laplace_kernel.py','centered_gp.py',
           'fit_centered_kernel.py','member_objective.py','model_common.py')
    origins={name:ROOT/name for name in names};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={name:sha(p) for name,p in origins.items()}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,p in origins.items():
        target=source/name
        if target.exists() and sha(target)!=files[name]:raise ValueError('Immutable source changed')
        if not target.exists():shutil.copyfile(p,target)
    arms=[
        ('E268_WarmExpertAdditiveResidualGP',dict(representation='warm',geometry='additive',inference='gaussian')),
        ('E269_WarmExpertPhysicalLAD',dict(representation='warm',geometry='additive',inference='laplace')),
        ('E270_WarmPooledGeometryControl',dict(representation='warm',geometry='pooled',inference='gaussian')),
        ('E271_RawTimeResidualGPControl',dict(representation='raw',geometry='pooled',inference='gaussian'))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=12,new_configurations_and_controls=4,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_16B.json'),earlier_feedback_sha256=sha(ROOT/'REVIEW_16A.json'),
        warm_history_sha256=sha(ROOT/'REVIEW_11.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        mechanism='Current-fit supervised W07 expert hidden/median features define a nonparametric covariance, replacing raw independent field products. Expert-wise sum geometry allows similarity in different expert representations; pooled agreement geometry is the exact same-feature control. Fit physical Time OOF residuals, keep Iron unchanged. Compare Gaussian posterior coefficients with regularized physical-residual LAD MAP on identical geometry.',
        causal_rationale='Converged Time-logMAP hurts samefoldGaussian2/2(-.037096/-.052280), despite betterfit. Direct rough/coupled predictors also loseW07. Instead of extending that likelihood or its optimizer, return to a lawful fit-bound learned representation and parent-residual origin. Earlier clamped/free warm correction selected mainlyepoch0, so a new nonparametric inference mechanism tests those warm activations rather than another small neural head or seed sweep.',
        controls=['E268/E270 use identical current-fit warm hidden tensors, target normalization, OOF residuals, parent, seed and three-hyperparameter Gaussian evidence budget; only sum-of-expert kernels vs agreement-product geometry differs.',
            'E268/E269 are exactly the same fit-only Gaussian geometry/noise; only final coefficients change to actual LAD MAP. Standardized physical residualLAD is proportional to TimeWMAPE data loss; regularizer still changes the full objective.',
            'E271 keeps physical residual and fitting protocol but changes representation to declared rawTime fields plus nominal onehot; this is an origin comparison, not a single-neuron causal ablation.',
            'All four preserve parentIron bitwise. Compare samefold W07 query prediction, never official scores.'],
        fit_scope='Thirteen existing Time expert checkpoints perstage must match ordered fit IDs, source/weights/metadata hashes and fit-only training provenance. They are frozen representations supervised by current-fit official labels, not unsupervised priors, external models, full-data deployment teachers or all19/7T2 networks. Reference feature means/std, OOF residual median/std, kernel/noise are rebuilt perstage. No query labels/inputs used to fit features, geometry, target transforms, noise or MAP.',
        objective='Gaussian marginal likelihood on standardized physical OOFTime residuals with one45iterationL-BFGS-B; no restart grid. Laplace arm freezes same covariance/noise and runs up to200ADMM iterations at1e-5 tolerances. This is two-stage evidence plusMAP, not fullLaplaceevidence or posterior-median integration.',
        qualification='Kernel training uses all lawful fit residual labels as supervised regression coefficients, not a self-label neighbor retrieval feature. In-sample train prediction includes ordinary fit influence and is not unbiased validation. Warmrepresentation has seen current-fit labels, may overfit residual geometry, and needs actual inner/query evidence. Epoch1 indicates one analytic fit, not one neural training epoch. There is no extra post-hoc output shrink/shift or amplitude grid.',
        source_attribution='DeepKernelLearning supplies the general learned-representation kernel idea. This frozen13-expert sum/agreement and physicalOOF residual estimator is original, not the paper joint spectral-mixture/inducing/Kronecker implementation.',
        primary_source='https://arxiv.org/abs/1511.02222',no_external_data_or_pretrained_weights=True,
        actual_new_tests=7,tests_report_sha256=sha(ROOT/'TEST_REPORT.json'),
        resource='SingleTime1377-row GP with3hyperparameters and atmost13feature groups; conservative2.8GB admission plus observedRSS and5GB reserve, eachworker1thread. Same existing daemon, no otherAI operation.',
        pending_old_jobs='Unfinished thirdTimeMAP and dualMAP controls continue normally; no inferred effect or modified snapshot.',
        status='tested and frozen; predictive benefit unknown',LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,
        complete_paper_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_17_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal)
    for i,(eid,cfg) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='expert_residual_gp.py',config=cfg,root=str(ROOT),
                fold=fold,seed=261002,order=1600+i*3+f,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_16B.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCAL ONLY; fit-bound learned expert geometry and physical OOF residual origin; reuseddev',
                official_scores_used_for_fit_calibration_or_reward=False)
            if cfg['representation']=='warm':
                job.update(requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'))
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate job')
            save(path,job)
    print(json.dumps(dict(jobs=12,source_hash=digest,status=proposal['status'])))

if __name__=='__main__':prepare()
