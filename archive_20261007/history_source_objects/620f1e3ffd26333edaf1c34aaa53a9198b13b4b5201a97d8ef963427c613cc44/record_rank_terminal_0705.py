from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent
P = ROOT / "rank_geometry_recovery_v1"
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
review_path = P / "ROOT_TERMINAL_REVIEW_0705.json"
review = read(review_path)
policy_path = P / "POLICY_CAUSAL_TERMINAL_REVIEW.json"
policy = read(policy_path)
assert review["cutoff_points"] == policy["terminal_completed_points"] == 299
assert policy["terminal_running"] == policy["terminal_ready"] == 0
assert policy["terminal_stop_classification"] == {
    "actual_latest_confident_decline_and_below_prior_best": 4,
    "predeclared_cap_or_declared_rungs_completed": 14}
proposal_path = P / "DEEP_DECODER_CAUSAL_PROPOSAL.json"
proposal = read(proposal_path)
assert proposal["minimum_finite_branch"]["new_decoder_jobs"] == 3
assert [v["completed_selected_step"] for v in proposal["minimum_finite_branch"]["fixed_geometry"]] == [20480,16384,1280]
review["terminal_policy_causal_review_sha256"] = sha(policy_path)
review["terminal_policy_counts"] = dict(dispatches=299, metric_feedbacks=299, feedback_model_updates_including_prior=300,
    negative_stops=4, administrative_caps=14, full_Dream_RSI_RRSI_replication=False)
matched = []
for f in ("dev0", "dev1", "dev2"):
    for o in ("time", "absolute_time", "dual"):
        l = {v["step"]:v for v in review["trajectories"][f"{f}|{o}|literal_mae"]}
        r = {v["step"]:v for v in review["trajectories"][f"{f}|{o}|rnc"]}
        matched.extend(dict(fold=f,origin=o,step=s,RNC_minus_literal_MAE=r[s]["inner_score"]-l[s]["inner_score"])
            for s in sorted(l.keys() & r.keys()))
review["actual_same_step_matched_risks"] = matched
review_path.write_text(json.dumps(review, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
registry_path = P / "reviewed_jobs.json"
reg = read(registry_path)
reg["root_curve_review_sha256"] = sha(review_path)
registry_path.write_text(json.dumps(reg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
receipt = dict(captured_utc=datetime.now(timezone.utc).isoformat(),root_terminal_review_sha256=sha(review_path),
    closed_checkpoint_points=299, actual_stateful_chains=18, actual_FIT_optimizer_updates=507904,
    worker_queue=0, model_training=False, old_source_changed=False, old_driver_restarted=False,
    normal_finite_completed=True, independent_audit_saved_forward=0, independent_audit_full_trajectory_rebuild=0,
    new_candidate_qualified=False, new_ZIP=False, native_shell_wrapper_exit_code=0,
    native_launch_receipt_sha256=sha(P/"NATIVE_LAUNCH_RECEIPT.json"),
    next_diagnostic_proposal_sha256=sha(proposal_path), next_prototype_and_toy_checks_authorized=True,
    next_official_FIT_jobs_launched=False, next_official_FIT_jobs_require_root_gate=True,
    next_phase_state="prototype_preparation_not_frozen_not_training",
    next_reason="Historical local-linear estimator applied to exactly frozen RNC geometry; source/tiny checks first, no parameter sweep or new-algorithm claim.",
    source_primary_links=["https://arxiv.org/abs/1807.11408","https://grf-labs.github.io/grf/reference/ll_regression_forest.html"],
    source_inference="Adaptive-kernel response correction motivates this bounded test; forest assumptions and guarantees do not establish performance for same-FIT RNC.",
    official_or_outer_or689_reward=False, forbidden_other_AI_roots_accessed=False)
(P/"ROOT_TERMINAL_SHORT_CHECK.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
prefix = (
    "最新07:05实际有限闭环：rank_geometry_recovery_v1全部18 stateful链/299 checkpoint、507904实际FIT优化updates正常完成，4真实负证据stop与14行政32768cap；0worker/0queue，driver536正常dead绝不恢复。"
    "全部299分三cut增量audit关闭，root亲读所有compact曲线/同step两风险/actualstrong父子与真实调度回放，ROOT_TERMINAL_REVIEW_0705 sha " + sha(review_path) + "。"
    "hash/AdamW/RNG/接续byte链有效；只读audit0savedforward/0完整优化轨迹重建不冒全tensor复训。终态299dispatch/299metricfeedback/300feedbackmodel含prior，策略真正用于实际调度但不冒完整DreamRSI/RRSI或policyuplift。"
    "cap不证明整类训练充分；RNC Time自己所选0/640/640均值strong-0.00131163739，rawTime/dual仍大幅负，无新合格candidate/ZIP。native shellwrapper已正常exit0且NATIVE_LAUNCH_RECEIPT存在，先前pending描述失效。"
    "新frozen_geometry_response_v1仅授权独立prototype+toy checks准备：三个rawTime既有selected20480/16384/1280固定RNC几何、同kernel bitexact constant对照与query-centered64D local slope ridge.1。V11已有同solver，明确深decoder机制检验不是新算法/新训练，未freeze/未启动officialFIT jobs。"
    "root下一短检查先亲审数学/隔离/tiny门禁，再决定实际FIT控制检查及独立冻结，不扫失败温度/ridge/step/seed，不把提案当候选。仍CPU-only、14单thread动态、其他AI完全保护；09冻结导出优先、11自足交付并只删除cpu-10-3-11。以下在训/296partial/143旧阶段覆盖均过时。\n\n"
)
sp = ROOT / "SUPERVISOR.txt"
sp.write_text(prefix+sp.read_text(encoding="utf-8"),encoding="utf-8")
print(json.dumps(dict(passed=True,closed=299,active=0,newcandidate=False,prototype_preparation_only=True,root_review_sha256=sha(review_path))))
