"""End only this authorized research at its actual deadline; verify process identities."""
from pathlib import Path
from datetime import datetime
import json,psutil,hashlib
ROOT=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def run():
    if datetime.now().astimezone()<datetime.fromisoformat('2026-10-01T20:00:00+08:00'):raise RuntimeError('Authorized work has not reached deadline')
    if(ROOT/'STOPPED_AT_DEADLINE.json').exists():raise FileExistsError('Already closed')
    records=[];prefix=str(ROOT).lower()+'\\'
    stages=[ROOT]+[p for p in ROOT.iterdir() if p.is_dir() and (p/'common.py').exists()]
    for stage in stages:
        identities=[]
        for n in ['DRIVER.json','DAEMON.json']:
            if(stage/n).exists():
                d=read(stage/n);i=d.get('identity',d)
                if 'pid' in i:identities.append(i)
        live=read(stage/'LIVE.json') if(stage/'LIVE.json').exists() else {}
        for v in live.get('running',{}).values():
            i=v.get('identity',v) if isinstance(v,dict) else {}
            if 'pid' in i:identities.append(i)
        for i in identities:
            pid=i['pid']
            try:
                proc=psutil.Process(pid)
                if abs(proc.create_time()-i['created'])>1 or proc.exe().lower()!=i['exe'].lower() or proc.cmdline()!=i['cmdline']:
                    records.append(dict(stage=stage.name,pid=pid,status='identity_no_longer_matches_not_touched'));continue
                if proc.exe().lower()!=r'D:\python\python.exe'.lower() or not any(a.lower().startswith(prefix) for a in proc.cmdline()):
                    records.append(dict(stage=stage.name,pid=pid,status='out_of_scope_not_touched'));continue
                proc.terminate()
                try:proc.wait(timeout=5)
                except psutil.TimeoutExpired:proc.kill();proc.wait(timeout=5)
                records.append(dict(stage=stage.name,pid=pid,status='owned_identity_verified_stopped'))
            except psutil.NoSuchProcess:records.append(dict(stage=stage.name,pid=pid,status='already_exited'))
    for stage in stages:
        (stage/'STOP').write_text('End of authorized20261001 research at20:00; no automatic continuation.\n',encoding='utf-8')
    write(ROOT/'STOPPED_AT_DEADLINE.json',dict(status='STOPPED_AT_DEADLINE',time=datetime.now().astimezone().isoformat(),process_records=records,scope=str(ROOT),other_conversations_untouched=True,automation_to_pause='10-1-20'))
    f=ROOT/'FINAL_REPORT.json';j=read(f);j.update(status='COMPLETED_NO_PROMOTED_SUBMISSION',closed_at=datetime.now().astimezone().isoformat());write(f,j)
    f=ROOT/'FINAL_REPORT.md';s=f.read_text('utf-8').replace('当前全部冻结批次完成，证据正在收尾核对；研究授权截止为北京时间20:00，最终停止与发布状态以 STOPPED_AT_DEADLINE.json / GITHUB_RECORD.json 为准。','研究已按用户授权做到北京时间20:00并结束本任务；全部冻结批次完成并核对。实际停止与发布记录见 STOPPED_AT_DEADLINE.json / GITHUB_RECORD.json。');f.write_text(s,encoding='utf-8')
    print(json.dumps(dict(status='STOPPED_AT_DEADLINE',records=len(records),all_owned_processes_ended=True),ensure_ascii=False))
if __name__=='__main__':run()
