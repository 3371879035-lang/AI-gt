"""A distributional / within-row representation reset after real pair evidence."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,os,shutil
ROOT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def prepare():
    review=json.loads((ROOT/'REVIEW_07.json').read_text('utf-8'))
    if len(review['observed'])!=12: raise ValueError('Read the actual pair outcomes first')
    files={n:sha(ROOT/n) for n in ('experiment_worker.py','model_common.py','distribution_attention.py')}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();source=ROOT/'snapshots'/digest[:20]
    source.mkdir(parents=True,exist_ok=True)
    for name,checksum in files.items():
        target=source/name
        if target.exists() and sha(target)!=checksum: raise ValueError('Frozen source changed')
        if not target.exists(): shutil.copyfile(ROOT/name,target)
    arms=[
        ('E229_ResidualCDFFieldAttention',dict(target_mode='parent_residual',objective='cdf',backbone='field_attention')),
        ('E230_ResidualCDFMLPControl',dict(target_mode='parent_residual',objective='cdf',backbone='mlp')),
        ('E231_ResidualPointFieldAttentionControl',dict(target_mode='parent_residual',objective='point',backbone='field_attention')),
        ('E232_DirectCDFFieldAttention',dict(target_mode='direct',objective='cdf',backbone='field_attention')),
    ]
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=12,configurations_and_controls=4,
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_07.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
        mechanism='Learn a conditional target histogram by exact integrated CRPS, read out its continuous median, and learn typed field interactions within each row instead of labeled neighbor transfer.',
        paired_controls=['E229 vs E231 isolates distributional supervision/readout with the same field Attention backbone',
                         'E229 vs E230 compares field Attention to an MLP under the same histogram objective',
                         'E229 vs E232 compares legal OOF-parent residual origin with independent absolute targets'],
        rationale='Direct pair loss is worse than pooled control on3/3 folds; train as well as query is far below W07. Residual pair loss has only1/3 W07 wins. Do not repeat the failed row-context/frozen-encoder recipe or tune its seeds.',
        supervision='Only current fit labels set histogram support/prior and loss; supports are rebuilt on refit. Internal selection chooses epochs by competition WMAPE. Query has no label-bearing context or cross-query attention.',
        primary_sources=['https://github.com/yandex-research/rtdl-revisiting-models',
                         'https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf'],
        source_scope='Architecture and proper-scoring ideas only; original small implementation, no source package, weights or external dataset downloaded.',
        no_joint_pc_in_this_batch=True,retain_pc_opportunity=True,engineering_tests=7,
        status='tested and frozen; accuracy unknown',official_scores_used=False,reused_dev=True,
        complete_paper_system=False,arbitrary_model_self_code=False)
    save(ROOT/'BATCH_08_PROPOSAL.json',proposal)
    for a,(identity,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='distribution_attention.py',config=config,
                root=str(ROOT),fold=fold,seed=261002,hypothesis=proposal['mechanism'],order=700+a*3+f,
                source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_07.json'),
                proposal_sha256=sha(ROOT/'BATCH_08_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_supervision_and_origin=True,
                claims_scope='LOCAL ONLY; reused dev; current-fit conditional distribution; within-row Attention; no context labels',
                official_scores_used_for_fit_calibration_or_reward=False)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists(): raise ValueError('Duplicate queue insertion')
            save(path,job)
    print(json.dumps({k:proposal[k] for k in ('jobs','source_hash','feedback_sha256','status')}))
if __name__=='__main__': prepare()
