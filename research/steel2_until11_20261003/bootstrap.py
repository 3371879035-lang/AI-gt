"""Copy immutable legal local inputs into this session; never write old roots."""
from pathlib import Path
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / '20261002_until22'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n', 'utf-8')

def main():
    for name in ('data', 'jobs', 'status', 'results', 'artifacts', 'logs', 'snapshots', 'proposals', 'reviews'):
        (ROOT/name).mkdir(exist_ok=True)
    evidence=[]
    for name in ('dataset.npz','protocol.json'):
        src=OLD/'data'/name; dst=ROOT/'data'/name
        if not dst.exists(): shutil.copyfile(src,dst)
        assert sha(src)==sha(dst)
        evidence.append(dict(source=str(src),copy=str(dst),sha256=sha(dst)))
    for name in ('parents_w07','warm_experts'):
        src=OLD/'data'/name; dst=ROOT/'data'/name
        if not dst.exists(): shutil.copytree(src,dst)
    # Rewrite only copied warm manifests. Frozen checkpoint/source bytes stay intact.
    for fold in ('dev0','dev1','dev2'):
        p=ROOT/'data/warm_experts'/fold/'manifest.json'
        obj=json.loads(p.read_text('utf-8'))
        for stage in ('selection','refit'):
            for entry in obj[stage]['entries']:
                for field in ('checkpoint_path','metadata_path','source_path'):
                    oldpath=Path(entry[field]); rel=oldpath.relative_to(OLD/'data/warm_experts') if oldpath.is_relative_to(OLD/'data/warm_experts') else oldpath.relative_to(ROOT/'data/warm_experts')
                    entry[field]=str(ROOT/'data/warm_experts'/rel)
                for field,digest in (('checkpoint_path','checkpoint_sha256'),('metadata_path','metadata_sha256'),('source_path','source_sha256')):
                    assert sha(entry[field])==entry[digest], field
        write(p,obj)
        parent=ROOT/'data/parents_w07'/fold
        for f in ('predictions.npz','metadata.json'):
            assert sha(parent/f)==sha(OLD/'data/parents_w07'/fold/f)
            evidence.append(dict(source=str(OLD/'data/parents_w07'/fold/f),copy=str(parent/f),sha256=sha(parent/f)))
    for name in ('model_common.py','git_transport_source.py'):
        if not (ROOT/name).exists(): shutil.copyfile(OLD/name,ROOT/name)
    if not (ROOT/'worker_template.py').exists(): shutil.copyfile(OLD/'warm_worker_template.py',ROOT/'worker_template.py')
    write(ROOT/'INPUT_PROVENANCE.json',dict(copied_inputs=evidence,official_training_only=True,
        old_roots_read_only=True,reused_development_folds=True,baseline='fold-local reconstructed W07',
        original_official_archive_verification='See existing steel2 data provenance; no new download or external data',
        warm_manifest_paths_relocated_without_changing_weights=True))
    settings=dict(session='20261003_until11',training_root=str(ROOT),python=r'D:\python\python.exe',
        dispatch_deadline_utc='2026-10-03T03:00:00+00:00',delivery_checkpoint_beijing='2026-10-03T11:00:00+08:00',
        candidate_freeze_priority_beijing='2026-10-03T10:00:00+08:00',finish_active_after_checkpoint=True,
        worker_threads=1,memory_reserve_gb=5.0,cpu_reserve_cores=2.0,
        worker_memory_estimates_gb={},git_branch='codex/steel2-until11-20261003',
        competition_upload='user only',gpu_enabled=False,paid_api=False,rl=False,
        official_scores_for_training_calibration_reward=False,
        foreign_directories_read_only=[r'D:\AI+钢铁',r'D:\AI+钢铁1'],
        history_use='source lineage, macro model comparisons, valid development mechanisms and prediction disagreement; no hidden-label inference')
    if not (ROOT/'SETTINGS.json').exists(): write(ROOT/'SETTINGS.json',settings)
    if not (ROOT/'reviewed_jobs.json').exists(): write(ROOT/'reviewed_jobs.json',[])
    print(json.dumps(dict(root=str(ROOT),copied=len(evidence),inputs_verified=True),ensure_ascii=False))

if __name__=='__main__': main()
