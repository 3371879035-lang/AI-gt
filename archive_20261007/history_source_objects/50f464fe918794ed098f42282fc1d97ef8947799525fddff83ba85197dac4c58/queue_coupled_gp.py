"""Freeze a genuinely joint-output covariance mechanism after actual feedback."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_14C.json').read_text('utf-8'))
    if len(review['observed'])!=5 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8')))<186:
        raise ValueError('Read the actual remaining controls first')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf-8'))
    if tests.get('coupled_gp_tests',{}).get('passed')!=8:raise ValueError('Joint contracts missing')
    smoke=json.loads((ROOT/'JOINT_GP_RESOURCE_SMOKE.json').read_text('utf-8'))
    settings=json.loads((ROOT/'SETTINGS.json').read_text('utf-8'))
    if smoke['fit_rows']!=1377 or not smoke['finite_value_and_gradient']:
        raise ValueError('Full-shape engineering resource check missing')
    if settings['worker_memory_estimates_gb']['coupled_gp.py']<1.35*smoke['peak_process_gb']:
        raise ValueError('Inadequate future memory reservation')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    files={name:sha(ROOT/name) for name in ('coupled_gp.py','fit_centered_kernel.py','model_common.py','experiment_worker.py')}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name in files:
        p=source/name
        if p.exists() and sha(p)!=files[name]:raise ValueError('Immutable frozen source changed')
        if not p.exists():shutil.copyfile(ROOT/name,p)
    arms=[('E263_JointLatentPrivateGP',dict(coupling='function')),
          ('E264_DiagonalLatentControl',dict(coupling='diagonal')),
          ('E265_CorrelatedNoiseControl',dict(coupling='noise'))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=9,configurations_and_controls=3,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_14C.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
        selected_policy=policy['selected_policy'],
        mechanism='K_ab(x,xprime)=B_ab*Kshared(x,xprime)+delta_ab*Kprivate_a(x,xprime), with PSD Cholesky output mixing. Distinct shared/private lengthscales create a nonseparable functional covariance. Observation covariance is fitted separately and absent from query-to-fit function kernels.',
        causal_rationale='Rough raw interaction GP improves its older independent smooth covariance on3/3 but loses W07 on3/3. Centering fails, converged Time remains negative, so move from independent-output estimation to actual latent cross-target transfer. Earlier shared-hyperparameter sklearn GP was not this block model. Residual correlation alone is not proof this will work.',
        controls=['E263 vs E264 tests learned functional cross-output coupling while retaining distinct private functions.',
            'E265 keeps functional mixing diagonal but learns same-fit-row observation correlation; it tests whether paired noise rather than functional transfer explains any gain.',
            'All use identical canonical Time fields/shared fields, all-field Iron private function, log targets, Ridge1 mean and nominal spout equality. Reused folds/local parents/seed are matched.',
            'Historical E262 is a reused independent-output rough kernel reference; shared/private decomposition itself changes in all three new arms, so E264 is the exact new-mechanism control.'],
        fit_scope='Current-fit log center/scale, current-fit Ridge means and GP joint marginal likelihood. Both current-fit labels are legal supervision. Query labels and input population never define covariance or preprocessing; refit rebuilds all components on its own current subset. No parent, full-deployment teacher or receipt correction.',
        optimizer='One capped45 L-BFGS-B, no restart/iteration/seed grid. Shared kernel order weights fixed [.1,.05,.05] to limit output-mixing amplitude redundancy; private variances remain fit-learned. Record termination and actual joint objective, not artificial separate-target curves.',
        computation='n<=1377, joint2n covariance about60MB per matrix, gradients contracted blockwise with only one n*n*parameter kernel tensor live. Full-shape synthetic single-objective smoke used1.676GB peak and9.93seconds; it is an engineering check, not full training peak proof. Reserve2.4GB perworker plus live observed-RSS admission, keeping5GB and CPU headroom. No foreign process changes.',
        resource_smoke_sha256=sha(ROOT/'JOINT_GP_RESOURCE_SMOKE.json'),
        tests_report_sha256=sha(ROOT/'TEST_REPORT.json'),new_implementation_tests=8,
        primary_sources=['https://arxiv.org/abs/1106.6251','https://arxiv.org/abs/1112.4394'],
        attribution='Original multiple-output kernel construction inspired by vector-valued kernel literature; neither downloaded pretrained model nor official complete paper implementation.',
        limitations=['Unknown prediction benefit until actual jobs complete.',
            'Nonseparable private functions allow transfer but do not guarantee positive transfer.',
            'GP fit posterior training score is a supervised fit diagnostic, not out-of-fold accuracy.',
            'Finite prefix replay changes scheduling only; Codex designed this source from feedback, not an autonomous unlimited research engine.',
            'Reused development partitions are not independent worlds or untouched final confirmation.'],
        status='tested and frozen; effectiveness unknown',LOCAL_ONLY=True,reused_dev=True,official_scores_used=False)
    dest=ROOT/'BATCH_15_PROPOSAL.json'
    if dest.exists():raise ValueError('Duplicate proposal')
    save(dest,proposal)
    for i,(eid,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='coupled_gp.py',config=config,
                root=str(ROOT),fold=fold,seed=261002,order=1400+i*3+f,source_directory=str(source),
                source_files=files,source_hash=digest,dataset_sha256=sha(ROOT/'data/dataset.npz'),
                protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_14C.json'),proposal_sha256=sha(dest),
                created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],
                protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCAL ONLY; actual shared-latent/private functional covariance; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Duplicate job')
            save(p,job)
    print(json.dumps(dict(jobs=9,source_hash=digest,status=proposal['status'])))

if __name__=='__main__':prepare()
