"""One recorded queued-order override from measured memory, never model edits."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    record=ROOT/'EXPERT_ADMISSION_UPDATE.json'
    if record.exists():raise FileExistsError('Do not repeat admission update')
    smoke=json.loads((ROOT/'EXPERT_KERNEL_RESOURCE_SMOKE.json').read_text('utf8'))
    if smoke['status']!='passed' or smoke['training_shape']!=[1377,845] or smoke['peak_rss_gb']>1.11:
        raise ValueError('Full-shape engineering measurement gate')
    settings_path=ROOT/'SETTINGS.json';settings=json.loads(settings_path.read_text('utf8'))
    old_profile=settings['worker_memory_estimates_gb']['expert_residual_gp.py']
    old_settings_sha=sha(settings_path)
    # About82% above full-shape measured RSS; real admission also accounts for
    # observed process RSS, projected running-worker growth and free5GB.
    settings['worker_memory_estimates_gb']['expert_residual_gp.py']=2.0
    save(settings_path,settings)
    jobpath=ROOT/'jobs/E268_WarmExpertAdditiveResidualGP__dev0.json'
    job=json.loads(jobpath.read_text('utf8'));statepath=ROOT/'status'/jobpath.name
    state=json.loads(statepath.read_text('utf8')) if statepath.exists() else {'status':'queued'}
    changed=False;old_order=job['order'];before=sha(jobpath)
    if state['status']=='queued':
        if job['source_hash']!='28410c6e645a7418d0d563e7612193735d5118a6be886c9f4f6fe323a8bba95e':
            raise ValueError('Different frozen model')
        job['order']=1504.5
        save(jobpath,job);changed=True
    save(record,dict(time=datetime.now(timezone.utc).isoformat(),kind='engineering_resource_and_queued_order_update',
        measurement_sha256=sha(ROOT/'EXPERT_KERNEL_RESOURCE_SMOKE.json'),measured_peak_rss_gb=smoke['peak_rss_gb'],
        previous_profile_gb=old_profile,new_profile_gb=2.,profile_margin_fraction=2./smoke['peak_rss_gb']-1,
        settings_before_sha256=old_settings_sha,settings_after_sha256=sha(settings_path),
        reordered_job=job['job_id'] if changed else None,previous_order=old_order,new_order=job['order'],
        job_before_sha256=before,job_after_sha256=sha(jobpath),
        reason='Earlier pending3GB dual-MAP cannot fit while a measured2GB learned-geometry worker may fit. Front-load one protected different-origin trial to avoid admission head-of-line blocking. This is a recorded Codex scheduling choice, not a new predictive score or arbitrary autonomous policy.',
        changed_only_pending_order=changed,running_sources_or_model_configs_modified=False,
        controller_restart_or_foreign_process_action=False,reserve_gb=5.,worker_threads=1,
        full_training_peak_not_measured=True,official_scores_used=False))
    print(json.dumps(dict(profile_gb=2.,pending_order_changed=changed,job_id=job['job_id'])))

if __name__=='__main__':main()
