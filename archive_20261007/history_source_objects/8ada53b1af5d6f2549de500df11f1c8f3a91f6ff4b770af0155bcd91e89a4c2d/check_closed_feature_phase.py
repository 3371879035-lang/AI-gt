"""Read-only own closed authority check; no SSH, mutation, scoring or training."""
import json
import sys
from pathlib import Path
import psutil

BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\feature_contrastive_v1')
sys.path.insert(0,str(BASE/'controller_v1'))
from control_schema import file_sha,digest,require

def check():
    authority=BASE/'production_v1/root_native_stop_consumption_v1/ROOT_NATIVE_STOP_CONSUMPTION.json'
    require(file_sha(authority)=='d631b32d00ad6a6b54727d02eddaef17dd85bdf98c75e1114e9e9ffd649d1819','Root STOP authority changed')
    root=json.loads(authority.read_text('utf8'))
    require(file_sha(root['after']['path'])==root['after']['sha256'],'Closed snapshot changed')
    snap=json.loads(Path(root['after']['path']).read_text('utf8'))
    require(digest(snap['state'])==snap['state_sha256'],'Native canonical state changed')
    native=snap['state'];c=native['controller']['state']
    require(digest(c)==native['controller']['state_sha256'],'Controller state changed')
    require(native['closed'] and native['attention'] is None and not native['managed'] and not native['awaiting_audit'] and not c['inflight'],'Not closed/empty')
    require(c['phase']=='stopped_fixed_recipe' and c['common_head_target']==6000,'Wrong scientific stop boundary')
    require(sum(x['SSL_updates']+x['head_updates'] for x in c['chains'].values())==108000,'Budget changed')
    require(len(c['decisions'])==1 and file_sha(root['decision']['path'])==root['decision']['sha256'],'Decision identity')
    identity=root['driver_identity'];status='confirmed_absent'
    try:
        p=psutil.Process(identity['pid'])
        if abs(p.create_time()-identity['create_time'])<=1e-6:
            require(p.exe()==identity['exe'] and p.cmdline()==identity['cmdline'],'Own live process identity changed')
            status='recorded_closing_driver_still_alive'
        else:status='recorded_identity_absent_PID_reused_no_other_fields_read'
    except psutil.NoSuchProcess:pass
    except psutil.Error:status='identity_unknown_failclosed'
    require(status!='identity_unknown_failclosed','Cannot establish own driver state')
    return dict(schema='feature_closed_readonly_status_v1',authority=str(authority),authority_sha256=file_sha(authority),
        snapshot=root['after'],phase=c['phase'],closed=True,completed_updates=108000,segments=18,saved_points=60,
        workers=0,queue=0,driver_identity_status=status,new_updates=0,new_audits=0,query_truth_reads=0,SSH_calls=0)

if __name__=='__main__':print(json.dumps(check(),ensure_ascii=False))
