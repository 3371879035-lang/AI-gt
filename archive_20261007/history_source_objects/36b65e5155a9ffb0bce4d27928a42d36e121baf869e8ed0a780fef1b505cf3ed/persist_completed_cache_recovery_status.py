"""Record real completion and unresolved pre-freeze source gates; never train."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,os
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    from refresh_state import alive
    cache=ROOT/'baseline_recovery/composed_risk_v1';rep=ROOT/'representation_recovery_v1'
    assert alive(read(cache/'DRIVER.json')) is False and alive(read(rep/'DRIVER.json')) is False
    assert read(cache/'COMPLETED.json')['completed']==378
    assert read(cache/'reviewed_jobs.json')['root_scientific_review_completed']
    assert read(rep/'COMPLETED.json')['counts']=={'stop':9}
    publication=ROOT/'publication/append_causal_20261003_bytes_repair'
    receipt=read(publication/'FINAL_PUBLICATION_RECEIPT.json');record=read(publication/'REMOTE_RECORD.json')
    assert receipt['passed'] and record['remote_double_confirmed'] and receipt['final_commit']==record['commit']
    s=read(rep/'STATE.json');selected=[]
    for name,row in s['jobs'].items():
        selected.append(dict(id=name,observed_steps=row['completed_steps'],best_steps=row['best_steps'],
            best_score=row['best_metrics']['score'],latest_score=row['latest_metrics']['score'],
            best_source=row['best_source_result'],status=row['status']))
    out=dict(at_UTC=datetime.now(timezone.utc).isoformat(),cache_completed378=True,cache_root_role_hash_review=True,
        cache_review_sha256=sha(cache/'reviewed_jobs.json'),cache_model_forward_not_repeated=True,
        representation_completed_points110_including9_initializations=True,representation_driver_normal_dead=True,
        representation_complete_root_causal_review_pending=True,selected=selected,
        head_source_still_not_frozen_or_prepared=True,head_real120epoch_optimizer_runs=0,
        head_remaining_gate='Save and exactly restore model, AdamW moments, NumPy and Torch RNG in physical-blind worker checkpoints.',
        head_previous_query_truth_protocol_repair_not_efficacy_failure=True,
        public_commit=record['commit'],publication_receipt_sha256=sha(publication/'FINAL_PUBLICATION_RECEIPT.json'),
        source_only_publication=True,new_official_score=False,new_complete_ZIP=False,no_other_task_touched=True)
    target=ROOT/'ROOT_COMPLETED_CACHE_RECOVERY_STATUS.json';target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text=("最新04点完成覆盖（UTC "+out['at_UTC']+"）：strict composed_risk_v1 cache378/378、READY、0fail，29272正常结束不恢复。root独立复核22冻源、378job与1485绑定文件哈希、27盲capsule确8keys、所有nested教师FIT/calibration只在mainFIT且排除raw-heldout、3OOF parent ID与输出，reviewed_jobs已关闭。该闭环没有重复teacher/optimizer/模型forward，是缓存角色与产物审核，不是新head分数。\n\n"
          "representation_recovery_v1已9链正常有限完成110checkpoint点（含9初始化），16040正常结束不恢复，全部至少8192观察、dev2 residual/noBypass到32768。root完整causal审计待解释；最新selected residual/noBypass owninner两fold小正一fold负，近常数输出风险待审计，不能称上下文学习或候选。旧控/失败配方不重跑，不按outer调epoch/mix。\n\n"
          "新head物理隔离source已改为HEAD_RUNTIME不含querytruth路由、独立METRIC_SESSION在6job盲gate之后评分；root另发现checkpoint必须补真实AdamW/NumPy/Torch RNG保存恢复，agent在未freeze源内修复。当前未actualprepare、没有新的120epoch head在训；cache/rep旧冻结源不改。通过必要exact-resume/source/actual12twoepoch gate后再root独立freeze并启动6job，不能照旧命令绕过。\n\n"
          "源码与精简聚合已remote双核验9b1a9c36b8af4307050933fd30d49e088f6313f3，42最终payload逐SHA exact；main/index/他人修改与32冻源保持，私有行数据/模型/预测/ZIP不发布。旧CRLF bytegate失败证据保留，新nonce隔离index/no-filters快进修复，无force。11点交付及只删除cpu-10-3-11不变。以下历史启动不表示当前仍训练。\n\n")
    p=ROOT/'SUPERVISOR.txt';old=p.read_text(encoding='utf-8');p.write_text(text+old,encoding='utf-8')
    print(json.dumps(dict(cache378_completed=True,representation110_points_completed=True,head_not_started=True,public_commit=record['commit'])))
if __name__=='__main__':main()
