"""Verify drained own controller and finalize the finite-session report."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
from controller import snapshot,read,save,owned_alive
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(supervision_deleted):
    settings=read(ROOT/'SETTINGS.json');deadline=datetime.fromisoformat(settings['dispatch_deadline_utc'])
    assert datetime.now(timezone.utc)>=deadline
    s=snapshot();closed=read(ROOT/'SESSION_CLOSED.json')
    assert closed and not s['controller_alive'] and not owned_alive(read(ROOT/'controller.json'))
    assert s['counts']==dict(queued=0,running=0,completed=106,failed=0,cancelled=0)
    assert not s['active'] and not s['unreviewed_results'] and s['reviewed_count']==106
    assert datetime.fromisoformat(closed['time'])>=deadline
    # SNAPSHOT.json is refreshed by routine status reads. Preserve this exact
    # closure timepoint separately so later reads cannot invalidate its binding.
    closure_snapshot=ROOT/'reviews/FINAL_CLOSURE_SNAPSHOT.json'
    save(closure_snapshot,s)
    review_paths=sorted((ROOT/'reviews').glob('*.json'))
    closure=dict(status='COMPLETE_NO_NEW_CANDIDATE',time=datetime.now(timezone.utc).isoformat(),
        controller_exit=closed,controller_identity=read(ROOT/'controller.json'),
        exact_controller_identity_no_longer_alive=True,execution_counts=s['counts'],reviewed_completed_jobs=106,
        last_dispatch_at=max(x['started_at'] for x in read(ROOT/'DISPATCH_LEDGER.json')),
        dispatch_deadline_utc=settings['dispatch_deadline_utc'],other_AI_processes_modified=False,
        new_candidate_count=0,official_evaluation_performed=False,
        supervision_automation_id='2-10-3-11',supervision_deleted=supervision_deleted,
        source_aggregate_branch=settings['git_branch'],
        report_path=str(ROOT/'FINAL_REPORT.md'),handoff_path=str(ROOT/'CPU_GPU_HANDOFF.txt'),
        complete_ledger_sha256=sha(ROOT/'REVIEW_LEDGER.json'),reviewed_jobs_sha256=sha(ROOT/'reviewed_jobs.json'),
        final_snapshot_path=str(closure_snapshot),final_snapshot_sha256=sha(closure_snapshot),review_files=len(review_paths),
        future_proposal_status='Source-only, not implemented or trained; no continued session')
    assert datetime.fromisoformat(closure['last_dispatch_at'])<deadline
    save(ROOT/'reviews/FINAL_SESSION_CLOSURE.json',closure)
    p=ROOT/'FINAL_REPORT.md';text=p.read_text('utf-8')
    old='本报告准备时控制器仍健康空闲；它按设置于北京时间11:00停止新增训练并自行退出，最终退出确认以SESSION_CLOSED.json和收尾快照为准。此报告不提前宣称已停机或已删除监督。'
    current='本任务控制器已于北京时间11:00:00按期限自然退出；PID、创建时间、exe及精确cmdline身份检查确认已不在运行。队列与在训数均为0，106个正式job全部完成并审阅，没有强杀任务或操作其他AI。'
    if old in text:text=text.replace(old,current)
    pending='11:00后不开始新训练；仅完成已有任务和证据收尾。控制器全部退出确认、最终发布核验后，只删除本任务监督2-10-3-11，不操作另一AI的cpu-10-3-11。'
    final='11:00后未开始新训练。本任务已完成证据收尾，最终确认见reviews/FINAL_SESSION_CLOSURE.json。'+('本条自动监督2-10-3-11已删除；另一AI的cpu-10-3-11未操作。' if supervision_deleted else '本条监督删除正在执行，另一AI的cpu-10-3-11未操作。')
    if pending in text:text=text.replace(pending,final)
    else:
        text=text.replace('本条监督删除正在执行，另一AI的cpu-10-3-11未操作。',
            '本条自动监督2-10-3-11已删除；另一AI的cpu-10-3-11未操作。' if supervision_deleted else '本条监督删除正在执行，另一AI的cpu-10-3-11未操作。')
    p.write_text(text,'utf-8')
    hp=ROOT/'CPU_GPU_HANDOFF.txt';h=hp.read_text('utf-8')
    h=h.replace('控制器现健康空闲，将按11:00期限自然退出；收尾确认SESSION_CLOSED/最终snapshot后只删除2-10-3-11。其他AI/监督/Git HEAD/index未碰。',
        '控制器已在北京时间11:00:00按期限自然退出，106job全审阅、没有queue/在训。'+('2-10-3-11已删除。' if supervision_deleted else '本条监督删除正在执行。')+'其他AI/监督/Git HEAD/index未碰。')
    if supervision_deleted:h=h.replace('本条监督删除正在执行。','2-10-3-11已删除。')
    hp.write_text(h,'utf-8')
    plan=read(ROOT/'RESEARCH_PLAN.json');plan['session_lifecycle']=dict(status='COMPLETE_NO_NEW_CANDIDATE',
        controller_exited=True,supervision_deleted=supervision_deleted,completed_jobs=106,closure_review='reviews/FINAL_SESSION_CLOSURE.json')
    save(ROOT/'RESEARCH_PLAN.json',plan)
    sp=ROOT/'SUPERVISOR.txt'
    if supervision_deleted and not sp.read_text('utf-8').startswith('SESSION COMPLETE'):
        sp.write_text('SESSION COMPLETE：北京时间2026-10-03 11:00控制器自然退出；106正式job全部完成/root审阅，无新增候选。2-10-3-11监督已删除。本目录不再新开训练。完整报告FINAL_REPORT.md、收尾证据reviews/FINAL_SESSION_CLOSURE.json，其他AI/目录/监督/Git未操作。\n'+sp.read_text('utf-8'),'utf-8')
    print(json.dumps({k:closure[k] for k in ('status','execution_counts','supervision_deleted','controller_exit')}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--supervision-deleted',action='store_true');main(p.parse_args().supervision_deleted)
