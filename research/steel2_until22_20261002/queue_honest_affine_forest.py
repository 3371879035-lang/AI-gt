"""Freeze locally affine label-separated estimation, not another tree budget sweep."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    feedback=json.loads((ROOT/'REVIEW_18.json').read_text('utf8'))
    if len(feedback['observed'])!=12 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=225:
        raise ValueError('Read completed negative scale controls first')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))
    if tests.get('honest_affine_forest_tests',{}).get('passed')!=7:raise ValueError('Missing actual contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('honest_affine_forest.py','model_common.py')}
    origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        target=source/n
        if target.exists() and sha(target)!=files[n]:raise ValueError('Immutable source changed')
        if not target.exists():shutil.copyfile(p,target)
    arms=[
        ('E276_DisjointAffineTimeForest',dict(origin='direct',estimation='disjoint',leaf='affine')),
        ('E277_AdaptiveReuseAffineControl',dict(origin='direct',estimation='reuse',leaf='affine')),
        ('E278_DisjointConstantLeafControl',dict(origin='direct',estimation='disjoint',leaf='constant')),
        ('E279_DisjointAffineResidualForest',dict(origin='residual',estimation='disjoint',leaf='affine'))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=19,jobs=12,new_configurations_and_controls=4,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_18.json'),prior_feedback_sha256=sha(ROOT/'REVIEW_17.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='Conditional scale is active but residual median stage selection collapses20/1/0; W07 -.005369/+.000813/-.001308. Direct piecewise-constant conditional location has fit6.3-6.4s andquery8s, well worse thanW07, not merely a lower selected stage. Retire unchanged scale/gradient recipe; change within-region representation and label-use mechanism rather than another stage/depth/learning-rate sweep.',
        mechanism='CART regions fit raw labels of one current-fit half; local affine penalized absolute-loss leaf coefficients fit the disjoint other half. Average independently partitioned members. Exact same-region label-reuse and constant-leaf controls isolate adaptive estimation and affine response. Separate OOF residual origin.',
        exact_controls=['E276/E277 share exact per-tree structure indices, raw-target CART regions and estimation sample counts; only coefficient label set changes from disjoint half to structure half. Label set contrast is not a claim that all statistical dependency vanishes.',
            'E276/E278 share partitions and disjoint coefficient samples; only local affine vs exact sample-median leaf response differs.',
            'E276/E279 change direct vs legalOOF residual target, so partitions also change; this is an origin contrast not isolated estimation ablation. All arms keep Iron exactparent.'],
        training='24 membermaximum, depth3, minimum64 structure rows/leaf; seeded without-replacement half splits per member, not bootstrap duplication. Leaf LP minimizes physical Time or physicalOOF residual meanabs error +.01sumabs slopes, intercept unpenalized. HiGHS one thread must return optimal and constraint-residual<=1e-6. No inner/query labels fit LP or CART. No fit-all target normalization in region or leaf fitting; targetmoments used only for declared zero-member baseline.',
        selection='Inner physical Time MAE selects0..24 forest prefixes; fixed selected member count rebuilt outerfit. Query labels only final metrics; no official score calibration/reward. Fit inputs canonicalTime fields+nominalonehot rebuilt eachstage, no sequenceinvented.',
        qualification='Architecture ideas from honest-tree estimation separation and local linear forests; this is a custom local LAD leaf forest, not complete GRF/local-linear-forest algorithm or their inference proof. Averaging local median estimates is not exact median of a forest predictive mixture. OOF residual labels share legitimate parent-training dependencies; no independent-world, conditional independence, honest inference or coverage guarantee. Train scores are ordinary in-sample, not out-of-bag generalization.',
        primary_sources=['https://www.gsb.stanford.edu/faculty-research/working-papers/local-linear-forests','https://arxiv.org/abs/1610.01271'],
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        pre_freeze_repair='Review caught fit-all target normalization bridging nominal label halves. CART and leafLP now use physical labels only from their declared half; mutation test verifies estimation labels cannot alter actual CART regions. Repair before any frozen research task.',
        resource='1.1GB admission plus observedRSS and5GBreserve; eachworker1thread includingHiGHS. Existing controller only, no otherAI modifications.',
        status='tested and frozen; effects unknown',LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,
        complete_paper_Dream_RSI_RRSI=False,code_designed_by_Codex=True)
    dest=ROOT/'BATCH_19_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal)
    for i,(eid,cfg) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='honest_affine_forest.py',config=cfg,
                root=str(ROOT),fold=fold,seed=261002,order=1800+i*3+f,source_directory=str(source),source_hash=digest,
                source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_18.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; changed local affine estimator and label separation; reused development folds',
                official_scores_used_for_fit_calibration_or_reward=False)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate job')
            save(path,job)
    print(json.dumps(dict(jobs=12,source_hash=digest,status=proposal['status'])))

if __name__=='__main__':main()
