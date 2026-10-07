"""Record this checkpoint without loading query truth or altering frozen code."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys
ROOT=Path(__file__).resolve().parent
R=ROOT/'rank_geometry_recovery_v1'
sys.path.insert(0,str(R/'snapshot'))
from resource_gate import read,save,alive

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    now=datetime.now(timezone.utc).isoformat()
    session=read(R/'SESSION.json');d=read(R/'DRIVER.json');live=read(R/'LIVE.json')
    assert alive(d) and not (R/'FAILED.json').exists()
    for n,h in session['sources'].items():assert sha(Path(session['snapshot'])/n)==h
    public=read(ROOT/'publication/append_rnc_20261003_v1/REMOTE_RECORD.json')
    assert public['remote_verified'] and public['root_head_index_tracked_dirty_preserved']
    save(R/'ROOT_CHECKPOINT_0620.json',dict(captured_utc=now,driver_identity=d,driver_alive=True,SESSION_sha256=sha(R/'SESSION.json'),
        frozen_source_hashes=session['sources'],reported_completed_checkpoint_points=live['completed_segments'],reported_active_workers=len(live['running']),
        reported_ready_chains=live['ready'],peak_parallel=live['peak_parallel'],training_failure_record_present=False,
        independent_runtime_review_sha256=sha(R/'RUNTIME_POLICY_FINAL_REVIEW.json'),actual_NEW_results_scientifically_reviewed=0,
        new_inner_or_outer_score_claimed=False,new_candidate_qualified=False,publication=public))
    if not (R/'reviewed_jobs.json').exists():
        save(R/'reviewed_jobs.json',dict(schema='actual_checkpoint_root_review_registry_v1',reviewed=[],root_scientific_review_completed=False,
            reason='New long training active. Engineering gates are separate from actual effectiveness review.',
            ENGINE_TESTS_sha256=sha(R/'ENGINE_TESTS.json'),ROOT_PRELAUNCH_GATE_sha256=sha(R/'ROOT_PRELAUNCH_GATE.json')))
    prefix=(f'最新RNC实际启动覆盖（UTC {now}）：rank_geometry_recovery_v1已root独立prepare冻结11source/9物理5-key packets/18新冷起点stateful链后nativeHidden BelowNormal唯一启动driver{d["pid"]} created{d["created"]}。'
        f'截点{live["completed_segments"]}已完成checkpoint点、{len(live["running"])}单thread worker、peak14、0FAILED，以实时snapshot为准；点含初始化/continuation，不是完成模型数。'
        '优先绝对snapshot/controller.py snapshot --run-dir本phase，只核对自己的真实DRIVER身份/日志。真实model/AdamW/NumPy/Torch RNG接续；历史99点选择的conditional_checkpoint已实用于decide/priority，新owninner反馈实际更新fit_feedback。'
        'same-init literal_MAE/RNC风险×合法OOF Time残差/独立absoluteTime/独立dual共6配置×3fold；direct对应parent槽物理NaN。单view RNC改编、所有legalFIT literal weighted-mean值输出，旧kernel不是新发明，不是完整TabPFN/DreamRSI/RRSI。'
        '15math+18actualFIT两步/resume+20policy+20engine+6byteexact资源重用及12actualcontrols门禁是工程证据。C063额外parent键协议已freeze前修复，原门禁保留、0actual优化重复。'
        '尚未亲审新long效果/盲outer/确认、没有新ZIP或官方分；8192grace/32768cap不证明充分。'
        'resources仅本任务记录+整机CPU/RAM，max14、CPU92/free3，禁止干预其他AI。源/聚合Git已remote verified '+public['commit']+'，36 committed payload逐字节SHA256门禁、main HEAD/index/他人脏修改保持，未公开rows/labels/models/prediction/CSV/ZIP。'
        '09点冻结导出优先/11点自足报告、只删除cpu-10-3-11不变。此后旧全部正常已完成driver不得恢复，以下未freeze或全部空闲描述过时。\n\n')
    sup=ROOT/'SUPERVISOR.txt';old=sup.read_text(encoding='utf-8-sig');tmp=sup.with_name(sup.name+'.rank.partial')
    tmp.write_text(prefix+old,encoding='utf-8');os.replace(tmp,sup)
    print(json.dumps(dict(driver=d['pid'],completed_points=live['completed_segments'],active_workers=len(live['running']),remote_verified=public['commit'],new_candidate=False),ensure_ascii=False))

if __name__=='__main__':main()
