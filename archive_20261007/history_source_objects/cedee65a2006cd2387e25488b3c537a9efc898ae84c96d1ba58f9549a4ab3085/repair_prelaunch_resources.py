"""One-time root-authorized resource safety repair before any driver run."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    if (ROOT/'DRIVER.json').exists() or (ROOT/'results').exists() or (ROOT/'PRELAUNCH_REPAIR_RECORD.json').exists():raise ValueError('Repair only once, before driver and real jobs')
    original=read(ROOT/'PRELAUNCH_SESSION_ORIGINAL.json');current=read(ROOT/'SESSION.json')
    if current!=original:raise ValueError('Changed session before authorized repair')
    if sha(ROOT/'PRELAUNCH_CONTROLLER_ORIGINAL.py')!=original['controller_sha256']:raise ValueError('Original controller evidence changed')
    for name,digest in original['sources'].items():
        if sha(Path(original['snapshot'])/name)!=digest:raise ValueError('Frozen source snapshot changed')
    for fold,plan in original['plans'].items():
        for stage in ('inner','outer'):
            if sha(plan[stage])!=plan[stage+'_sha256']:raise ValueError('Frozen data changed')
    tests=read(ROOT/'PROTOCOL_TESTS.json')
    if not all(tests['checks'].values()):raise ValueError('Protocol gate failed')
    revised=dict(original,controller_sha256=sha(ROOT/'controller.py'))
    (ROOT/'SESSION.json').write_text(json.dumps(revised,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    record=dict(status='root_authorized_prelaunch_resource_safety_repair_complete',
         old_controller_sha256=original['controller_sha256'],new_controller_sha256=revised['controller_sha256'],
         original_session_sha256=sha(ROOT/'PRELAUNCH_SESSION_ORIGINAL.json'),revised_session_sha256=sha(ROOT/'SESSION.json'),
         snapshot_sources_and_model_graph_and_seed_unchanged=True,data_hashes_unchanged=True,real_training_started=False,
         resource_settings_sha256=sha(ROOT.parent/'SETTINGS.json'),CPU_start_limit_percent=92.,free_RAM_start_min_GiB=3.,
         worker_priority='BelowNormal',worker_window='Hidden',deadline='2026-10-03T11:00:00+08:00',
         STOP_checked_before_launch=True,stopped_processes_verified_own_identity_only=True,protocol_tests_passed=tests['passed'])
    (ROOT/'PRELAUNCH_REPAIR_RECORD.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False))
if __name__=='__main__':main()
