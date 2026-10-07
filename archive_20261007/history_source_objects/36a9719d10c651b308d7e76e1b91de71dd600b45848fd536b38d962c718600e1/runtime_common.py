"""Portable stdlib capsule/freeze/PID checks; no models, processes or training."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
import time

SOURCE_FILES = ('source/source_engine.py','source/model.py','source/primitive.py','source/sam_engine.py',
                'runtime_common.py','research_worker.py','research_controller.py','cuda_contract_gate.py')
PLAN = dict(scope='repeat_f0_inner',seed=263003,methods=['rho0_doublepass','sam_rho005'],
            target_steps=1000,checkpoint_points=[0,500,1000],total_updates=2000,max_threads=2,device='cuda:0')
PACKET_SHA='7572bc50c2592f78d24416eac938cf88c2fe968a36728b2229616f34a5366042'
ROOT_CLOSED_SHA='0f9630c54552470067cfd72687d07c1ab952179c0e6092854cc86d1e42e68d99'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def own_identity():
    result=dict(pid=os.getpid(),executable=str(Path(sys.executable).resolve()),argv=sys.argv,
                recorded_at_unix=time.time(),identity_scope='this_process_only')
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        kernel.GetProcessTimes.restype=wintypes.BOOL
        times=[wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(kernel.GetCurrentProcess(),*[ctypes.byref(t) for t in times]):
            raise OSError(ctypes.get_last_error(),'Cannot obtain own process creation identity')
        ticks=(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime
        kernel.GetCommandLineW.restype=wintypes.LPWSTR
        result.update(create_time=ticks/10_000_000-11644473600,creation_FILETIME_ticks=ticks,
                      actual_command_line=kernel.GetCommandLineW())
    elif sys.platform.startswith('linux'):
        stat=Path('/proc/self/stat').read_text(encoding='utf-8')
        tail=stat[stat.rfind(')')+2:].split()
        start_ticks=int(tail[19])
        hz=os.sysconf('SC_CLK_TCK')
        uptime=time.clock_gettime(time.CLOCK_BOOTTIME)
        result.update(start_time_ticks=start_ticks,start_tick_frequency=hz,
                      create_time=time.time()-uptime+start_ticks/hz,
                      actual_command_line=Path('/proc/self/cmdline').read_bytes().replace(b'\0',b' ').decode('utf-8'))
    else:
        raise RuntimeError('Only existing Windows/Linux environments are supported')
    return result

def validate_capsule(capsule):
    if Path(capsule).is_symlink():raise ValueError('Capsule may not be a symlink')
    capsule=Path(capsule).resolve()
    allowed=set(SOURCE_FILES)|{'CAPSULE.json','input_packet.pt'}
    actual=set()
    for entry in capsule.rglob('*'):
        if entry.is_symlink() or getattr(entry,'is_junction',lambda:False)():raise ValueError('Capsule contains a symlink/junction')
        if entry.is_dir() and entry.relative_to(capsule).as_posix()!='source':
            raise ValueError('Capsule contains an unlisted directory')
        if entry.is_file():actual.add(entry.relative_to(capsule).as_posix())
    if actual!=allowed:raise ValueError('Capsule physical file inventory is not the explicit source+singleFIT whitelist')
    path=capsule/'CAPSULE.json';m=read(path)
    if set(m)!={'schema','source_hashes','packet','plan','prerequisites'} or m['schema']!='cold_sam_private_capsule_v1' \
            or m['plan']!=PLAN or set(m['source_hashes'])!=set(SOURCE_FILES):
        raise ValueError('Capsule source inventory or fixed plan differs')
    for name,digest in m['source_hashes'].items():
        if sha(capsule/name)!=digest:raise ValueError('Capsule source hash differs: '+name)
    p=m['packet']
    if set(p)!={'file','sha256','scope','FIT_rows','query_rows','FIT_ids_sha256','query_truth_physically_absent'} \
            or p['file']!='input_packet.pt' or p['sha256']!=PACKET_SHA or p['scope']!=PLAN['scope'] \
            or p['FIT_rows']!=1468 or p['query_rows']!=368 or p['query_truth_physically_absent'] is not True:
        raise ValueError('Only the exact current f0 FIT-only packet is permitted')
    if sha(capsule/p['file'])!=p['sha256']:raise ValueError('Packet file bytes differ')
    if set(m['prerequisites'])!={'math_gate_sha256','CPU_composite_gate_sha256','proposal_sha256'} \
            or any(not isinstance(v,str) or len(v)!=64 for v in m['prerequisites'].values()):
        raise ValueError('Required source-bound prerequisite receipts are absent')
    return m,sha(path)

def validate_freeze(capsule,freeze_path):
    m,manifest_sha=validate_capsule(capsule)
    f=read(freeze_path)
    keys={'schema','status','capsule_manifest_sha256','source_hashes','packet_sha256','scope','seed','methods',
          'target_steps','checkpoint_points','total_updates','max_threads','device','final_cuda_gate',
          'root_closed_review_sha256','proposal_sha256'}
    if set(f)!=keys or f['schema']!='cold_sam_research_freeze_v1' or f['status']!='valid' \
            or f['capsule_manifest_sha256']!=manifest_sha or f['source_hashes']!=m['source_hashes'] \
            or f['packet_sha256']!=m['packet']['sha256'] \
            or f['root_closed_review_sha256']!=ROOT_CLOSED_SHA \
            or f['proposal_sha256']!=m['prerequisites']['proposal_sha256'] \
            or any(f[key]!=value for key,value in PLAN.items()):
        raise ValueError('Independent research freeze does not match the fixed capsule protocol')
    gate=f['final_cuda_gate']
    if set(gate)!={'path','sha256'} or not Path(gate['path']).is_absolute() or sha(gate['path'])!=gate['sha256']:
        raise ValueError('Concrete final CUDA gate receipt is not hash-bound')
    g=read(gate['path'])
    if g.get('schema')!='cold_sam_CUDA_engineering_gate_v1' or g.get('passed') is not True \
            or g.get('capsule_manifest_sha256')!=manifest_sha or g.get('source_hashes')!=m['source_hashes'] \
            or g.get('packet_sha256')!=m['packet']['sha256'] or g.get('query_truth_read') is not False \
            or g.get('research_training_updates')!=0 or g.get('same_device_split_resume_complete_state_exact') is not True \
            or g.get('rho0_ordinary_training_state_exact') is not True or g.get('both_fresh_saved_decoders_exact') is not True:
        raise ValueError('Final actual CUDA engineering contract did not pass')
    return m,f,sha(freeze_path)
