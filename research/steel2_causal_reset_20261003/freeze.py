"""Freeze only a reviewed causal batch, with no mutable source import."""
from pathlib import Path
import hashlib,json,shutil
from runner import ROOT,sha,put,now,read
from research_policy import eligible

PARAMETER_ONLY_KEYS=frozenset(('seed','lr','learning_rate','width','depth','dropout','penalty','lambda',
    'lambda_l2','max_steps','iterations','rank','step','radius','clock','projection_rank'))

def same_scientific_recipe(previous_config,candidate_config):
    """A rejected mechanism cannot return through a cosmetic parameter change."""
    scientific=lambda config:{k:v for k,v in config.items() if k not in PARAMETER_ONLY_KEYS}
    return scientific(previous_config)==scientific(candidate_config)
def check_feedback_gate(candidates,hashes,review):
    """Reject the same scientific source/config even if worker bytes changed."""
    history=read(ROOT/'REVIEW_LEDGER.json',[])
    for candidate in candidates:
        module_hash=hashes[candidate['module']]
        for event in history:
            if event.get('decision')!='reject_recipe':continue
            # Actual internal-selection pilots can stop before an outer job.
            rejected_configs=event.get('rejected_configs',[event.get('rejected_config',{})])
            if event.get('rejected_module_sha256')==module_hash and any(same_scientific_recipe(
                    prior,candidate['config']) for prior in rejected_configs):
                raise ValueError('Already rejected scientific recipe; worker/seed changes cannot rescue it')
            for binding in event.get('result_bindings',[]):
                previous=read(ROOT/'jobs'/(binding['job']+'.json'))
                if previous is None:continue
                recipe=hashlib.sha256(json.dumps(dict(source=previous['source_hash'],config=previous['config']),sort_keys=True).encode()).hexdigest()
                if recipe!=event.get('recipe_hash'):continue
                if same_scientific_recipe(previous['config'],candidate['config']) and previous['source_files'][previous['module']]==module_hash:
                    raise ValueError('Already rejected scientific recipe; worker/seed changes cannot rescue it')
        proposal=dict(recipe_hash=hashlib.sha256(json.dumps(dict(module_source=module_hash,config=candidate['config']),sort_keys=True).encode()).hexdigest(),
            root_reviewed_source_tests_and_smoke=True,exact_control=candidate.get('exact_control'),
            one_causal_change=bool(review.get('causal_change')),official_feedback_for_fit=review.get('official_feedback_for_fit',False),
            repeat_seed_or_parameter_only=review.get('repeat_seed_or_parameter_only',False))
        if not eligible(proposal,history):raise ValueError('Feedback/causal proposal gate rejected batch')
def freeze(candidates,files,batch,root_review,folds=('dev0','dev1'),worker_name='experiment_worker_v2.py',seed=261003):
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
        raise ValueError('Explicit frozen integer seed must fit uint32')
    gate=ROOT/'reviews'/root_review
    review=json.loads(gate.read_text(encoding='utf-8'))
    if review['status']!='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED':raise ValueError('Engineering review absent')
    if any(Path(path).resolve().is_relative_to(ROOT) is False for path in files.values()):
        raise ValueError('Only owned source files can enter new snapshot')
    if not folds or len(set(folds))!=len(folds) or not set(folds)<={'dev0','dev1'}:raise ValueError('Explicit known folds only')
    worker=(ROOT/worker_name).resolve()
    if worker.parent!=ROOT:raise ValueError('Owned worker only')
    origins={'experiment_worker.py':worker,**files}
    hashes={name:sha(path) for name,path in origins.items()}
    if review['source_files']!={n:hashes[n] for n in files}:raise ValueError('Root-reviewed source bytes differ')
    check_feedback_gate(candidates,hashes,review)
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    folder=ROOT/'snapshots'/digest[:20];folder.mkdir(exist_ok=True)
    for name,path in origins.items():
        out=folder/name;out.parent.mkdir(parents=True,exist_ok=True)
        if not out.exists():shutil.copyfile(path,out)
        if sha(out)!=hashes[name]:raise ValueError('Snapshot altered')
    proposal=ROOT/'proposals'/(batch+'.json')
    put(proposal,dict(status='ROOT_APPROVED_FROZEN_BATCH',batch=batch,source_hash=digest,
        source_files=hashes,root_review_path=str(gate),root_review_sha256=sha(gate),candidates=candidates,time=now(),
        official_scores_for_fit=False,reused_development_folds=True,expected_folds=list(folds),job_seed=seed))
    jobs=[]
    for fold in folds:
        parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text(encoding='utf-8'))
        for c in candidates:
            key=c['experiment_id']+'_'+fold
            job=dict(c,job_id=key,root=str(ROOT),fold=fold,seed=seed,source_directory=str(folder),
                source_files=hashes,source_hash=digest,proposal_path=str(proposal),proposal_sha256=sha(proposal),
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],memory_estimate_gib=c.get('memory_estimate_gib',1.4))
            if c.get('requires_warm_experts'):
                job['warm_manifest_sha256']=sha(ROOT/'data/warm_experts'/fold/'manifest.json')
            path=ROOT/'jobs'/(key+'.json')
            if path.exists():raise ValueError('Never overwrite existing frozen job')
            put(path,job);jobs.append(key)
    return dict(batch=batch,source_hash=digest,jobs=jobs)
