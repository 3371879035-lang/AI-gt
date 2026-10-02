"""Preserve initial unlaunched registration, bind corrected resource guard."""
from pathlib import Path
import shutil
from controller import ROOT,read,write,sha,timestamp


def main():
    run=ROOT/'deep_run'
    results_exist=(run/'results').exists() and any((run/'results').glob('*/RESULT.json'))
    if (run/'DRIVER.json').exists() or results_exist:
        raise RuntimeError('Prelaunch repair is forbidden after actual launch')
    old=read(run/'SESSION.json');state=read(run/'STATE.json')
    if state['completed_segments']!=0 or any(r['status']!='queued' for r in state['jobs'].values()):
        raise RuntimeError('This is not a prelaunch registration')
    preserved=run/'pre_launch_registration_01';preserved.mkdir(exist_ok=False)
    for path in (run/'SESSION.json',run/'STATE.json',ROOT/'RUN_CONFIG.json'):
        shutil.copy2(path,preserved/path.name)
    config=read(ROOT/'RUN_CONFIG.json')
    config.update(max_workers=11,minimum_free_gb=3.,start_below_cpu_percent=92.)
    write(ROOT/'RUN_CONFIG.json',config)
    updated=dict(old);updated.update(config=config,controller_sha256=sha(ROOT/'controller.py'),
        policy_source_sha256=sha(ROOT/'policy.py'))
    write(run/'SESSION.json',updated)
    write(run/'PRE_LAUNCH_RESOURCE_REPAIR.json',dict(at=timestamp(),
        reason='Root review requested high-load aggregate CPU/RAM guard, below-normal worker priority and STOP-before-launch check.',
        before_session_sha256=sha(preserved/'SESSION.json'),after_session_sha256=sha(run/'SESSION.json'),
        source_controller_sha256=updated['controller_sha256'],policy_sha256=updated['policy_source_sha256'],
        preserved_directory=str(preserved),actual_training_already_started=False,
        old_deep_snapshot_changed=False,completed_training_repeated=0,
        final_limits=dict(max_workers=11,minimum_free_gb=3.,start_below_cpu_percent=92.,
                          worker_priority='below_normal',GPU_used=False)))
    print('Preserved initial unlaunched evidence and bound corrected final controller')


if __name__=='__main__':main()
