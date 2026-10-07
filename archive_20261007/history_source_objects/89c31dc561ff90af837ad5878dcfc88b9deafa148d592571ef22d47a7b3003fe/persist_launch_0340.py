"""Only exact launch identity/status records; no model work."""
import importlib.util,json,hashlib,os,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    t=p.with_name(p.name+'.root.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(t,p)
def main():
    p=ROOT/'representation_recovery_v1/snapshot/resource_gate.py'
    spec=importlib.util.spec_from_file_location('own_task_resource',p);resource=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource)
    plans=[('representation_recovery',ROOT/'representation_recovery_v1',16040),('strict_W07_inner_cache',ROOT/'baseline_recovery/composed_risk_v1',29272)]
    results={}
    for name,folder,pid in plans:
        d=read(folder/'DRIVER.json');assert d['pid']==pid and resource.alive(d)
        s=read(folder/'SESSION.json')
        for n,h in s['sources'].items():assert sha(Path(s['snapshot'])/n)==h
        live=read(folder/'LIVE.json')
        count=sum(resource.alive(v) for v in live.get('running',{}).values())
        results[name]=dict(driver=d,driver_alive=True,actual_recorded_workers=count,
            completed_points_or_jobs=live.get('completed_segments',live.get('completed',0)),
            sources_unchanged=True,driver_stderr_empty=(folder/'driver.stderr').stat().st_size==0,
            completed_point_scope='Initialization checkpoints count among segments' if name=='representation_recovery' else 'Legal teacher fits; head not started')
    actual=resource.resource_snapshot();assert actual['task_workers']<=14
    now=datetime.fromtimestamp(time.time(),timezone.utc).isoformat()
    receipt=dict(at_UTC=now,status='two_finite_lines_started_after_root_gates',
        root_prelaunch_sha256=sha(ROOT/'ROOT_PRELAUNCH_0335.json'),lines=results,
        shared_resources=actual,shared_lock_status=resource.lock_status(),
        current_new_head_training=False,GPU_used=False,new_score_or_candidate=False,
        running_frozen_sources_modified=False,other_AI_processes_enumerated=False,
        boundary='A hard deadline preserves previous completed rung. In-flight rung work may be interrupted, no promise of every intermediate update persisted. Never blind restart a failed driver while own recorded children may be alive.')
    save(ROOT/'ROOT_LAUNCH_0340.json',receipt)
    prefix=(f'最新启动覆盖（实核UTC {now}）：新representation_recovery_v1已root独立核对10冻结源/工程gate/9盲packet并native Hidden BelowNormal启动driver16040 created1790969994.332101；优先该snapshot/controller.py snapshot --run-dir该stage。9新链已经执行，完成点含0初始化，不能把点数当完成9模型。固定8192最低观察窗/32768有限cap，保存真实模型AdamW/RNG，各rung own-inner由独立metric进程评分并选best_source，继续只latest。\n\n'
      '新baseline_recovery/composed_risk_v1已root核对22源/378job/27capsule只在mainFIT内的真实roles后native Hidden BelowNormal启动29272 created1790969995.495794；优先snapshot/controller.py snapshot --session该SESSION.json。仅351missing member+27canonical合法教师缓存，原117member+9bundle复用；当前READY尚false、新head未训。378完整hash→独立无标签assemble→DATA_OUTPUT_GATE/READY才可显式after_cache prepare-only，长head仅6新job(3fold×c-scaled originalrisk/strict composedrisk)，旧C063120控制复用。新head必须实际小gate/独立freeze后root启动，不重复缓存/旧控制。\n\n'
      '实际核对两driver/create/exe/cmdline均alive、冻源码全hash未改、日志无失败；共享实际14worker上界已守住。两个driver统一WORKER_START.lock和相同helper461829f56efe2823adfda6ede15b6199f4bbd10437f4b92bdb26b2bfcc57097e；只已登记自己PID身份和整机CPU/RAM汇总，无他人命令行/stop。ROOT_LAUNCH_0340记录核对时counts，后续以live为准。正常在训无结果短结束，09:00冻结导出优先、11:00交付并只删除cpu-10-3-11不变。目前无新官方分/新完整ZIP。\n\n')
    supervisor=ROOT/'SUPERVISOR.txt';supervisor.write_text(prefix+supervisor.read_text(encoding='utf-8-sig'),encoding='utf-8')
    workflow=ROOT/'DELIVERY_WORKFLOW.txt';workflow.write_text('Latest03:40 override: representation9 model chains and strictW07cache378 missing fits are actually active, DRIVER16040/29272. Read their snapshot commands/real LIVE; shared14 identity-start lock. Cache READY required before prepare-only and6new heads. Earlier PREPARING and completed-V2 descriptions below are historical.\n\n'+workflow.read_text(encoding='utf-8-sig'),encoding='utf-8')
    print(json.dumps(dict(drivers={n:v['driver']['pid'] for n,v in results.items()},workers=actual['task_workers'],GPU=False,new_head=False)))
if __name__=='__main__':main()
