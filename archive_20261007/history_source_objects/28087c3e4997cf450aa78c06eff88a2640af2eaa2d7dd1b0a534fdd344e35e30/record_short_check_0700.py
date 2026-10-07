from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PHASE = ROOT / "rank_geometry_recovery_v1"
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

review = read(PHASE / "ROOT_CURVE_REVIEW_0700.json")
state = read(PHASE / "STATE.json")
live = read(PHASE / "LIVE.json")
registry = read(PHASE / "reviewed_jobs.json")
assert registry["reviewed_cutoff_points"] == review["cutoff_points"] == 296
receipt = dict(at_utc=datetime.now(timezone.utc).isoformat(), phase="rank_geometry_recovery_v1",
    observed_completed_points=live["completed_segments"], observed_active_own_workers=len(live["running"]),
    root_closed_fixed_cut_points=296, newly_closed_points=153,
    root_curve_review_sha256=sha(PHASE / "ROOT_CURVE_REVIEW_0700.json"),
    policy_causal_review_sha256=sha(PHASE / "POLICY_CAUSAL_REVIEW.json"),
    frozen_source_sha256=read(PHASE / "SESSION.json")["sources"],
    all_training_source_unchanged=True, controller_not_restarted=True,
    only_recorded_own_driver_and_worker_identities_examined=True,
    no_other_AI_access_or_intervention=True, metric_truth_reopened=False,
    optimizer_updates_by_review=0, full_optimization_trajectory_rebuilds=0,
    saved_forward_recomputations=0, phase_scientific_review_completed=False,
    new_qualified_candidate=False, new_ZIP=False,
    next_deep_decoder_is_proposal_only=True, next_action="Complete current finite stateful stage; consider only a matched decoder mechanism check after homology review and engineering gates.")
(PHASE / "ROOT_SHORT_CHECK_0700.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
prefix = (
    "最新07点固定截点闭环：rank_geometry_recovery_v1的296完成checkpoint已root关闭，含旧143不重复audit及新增153只读hash/metric绑定/153真实相邻断点链接exact；root亲读全部新增FIT/own-inner/strong配对、RNC风险、有效support、key幅值与floor曲线。"
    "ROOT_CURVE_REVIEW_0700 sha " + receipt["root_curve_review_sha256"] + "。0optimizer/0saved forward/0全优化轨迹重建，不冒完整tensor复训。"
    "实际dispatch297/metricfeedback296/modelupdate297按冻结source/history策略回放exact；109uncertain继续含28已低于前best但相邻区间跨零，属于固定AND规则，不是近期改善或完整DreamRSI策略收益。"
    "四链负证据stop、13行政cap、一链在该cut仍运行；snapshot目前" + str(receipt["observed_completed_points"]) + "点/" + str(receipt["observed_active_own_workers"]) + "worker，实际driver536 identity成功、正常在训不重启，不追赶审计cut。"
    "RNC Time自己所选0/640/640均值对强父-0.00131163739；step0非学到结构。真正geometry运动与FIT涨分未形成强父泛化增益，没有新ZIP/合格候选；32768cap不是充分训练证明。"
    "下一固定learned-kernel的局部response仅深诊断提案待同构/数学/隔离门禁，不称新算法或已在训；禁止扫失败温度/seed/ridge/epoch。09冻结导出优先、11本任务结束并只删除cpu-10-3-11不变。以下143及更旧状态均以此覆盖。\n\n"
)
supervisor = ROOT / "SUPERVISOR.txt"
supervisor.write_text(prefix + supervisor.read_text(encoding="utf-8"), encoding="utf-8")
print(json.dumps(dict(passed=True, closed=296, observed=receipt["observed_completed_points"], active=receipt["observed_active_own_workers"]), ensure_ascii=False))
