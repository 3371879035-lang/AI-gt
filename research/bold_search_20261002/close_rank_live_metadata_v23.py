"""Clear stale live entries only after complete independent audits."""
from datetime import datetime
import psutil
from common import ROOT,read,write,alive
phase=ROOT/'rank_origin_v23';r=read(phase/'FEEDBACK_REVIEW.json')
if not r['all_checks_passed'] or not r['root_interpretation_complete'] or r['completed_unique_jobs']!=62:raise ValueError('Complete review required')
driver=read(phase/'DRIVER.json')['identity'];prior=read(phase/'LIVE.json')
if alive(driver) or any(alive(d) for d in prior['running'].values()):raise ValueError('Own process remains active')
write(phase/'LIVE.json',dict(stage='completed_after_metadata_recovery',running={},queued=0,
    cpu_percent=psutil.cpu_percent(interval=.1),free_gb=psutil.virtual_memory().available/2**30,
    peak_parallel=prior['peak_parallel'],completed_inner=33,completed_outer=29,
    updated=datetime.now().astimezone().isoformat(),stale_live_cleared_after_actual_identity_and_independent_review=True))
print('Only completed own-task live metadata cleared; no processes stopped')
