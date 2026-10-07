import json, shutil
from pathlib import Path

s = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_program_dream_v14")
d = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_program_dream_v16")
d.mkdir(exist_ok=True)
for name in ("caps", "runner.py", "master.py", "master_local.py", "master_cloud.py", "replay_v14.py", "search_core.py", "protocol.py", "README_V14.md", "CAPSULE_CONTRACT_V14.json"):
    src = s / name; dst = d / name
    if src.is_dir(): shutil.copytree(src, dst, dirs_exist_ok=True)
    else: shutil.copy2(src, dst)
r = (d / "runner.py").read_text(encoding="utf-8")
r = r.replace("POLICY_SELECTION_V14.json", "POLICY_SELECTION_V16.json").replace("strict_program_dream_result_v14", "strict_program_dream_result_v16")
(d / "runner.py").write_text(r, encoding="utf-8")
for name in ("master.py", "master_local.py"):
    p = d / name
    p.write_text(p.read_text(encoding="utf-8").replace("strict_program_dream_v14", "strict_program_dream_v16"), encoding="utf-8")
pol = {"schema":"dream_rsi_replay_policy_selection_v16", "status":"EXPLICIT_BRANCH_POLICY", "selected_policy":"dual_worst", "source_policy":"POLICY_SELECTION_V14.json", "selection_reason":"V15 novelty bonus was equal for all unseen actions and reproduced rank_greedy; V16 selects the candidate maximizing the worse target gain", "selection_uses_outer_labels":False, "query_labels_loaded":False, "unknown_actions_fabricated":False, "cross_world_rewards_mixed":False, "candidate_zip_created":False, "official_score":None}
(d / "POLICY_SELECTION_V16.json").write_text(json.dumps(pol, indent=2), encoding="utf-8")
print(d)
