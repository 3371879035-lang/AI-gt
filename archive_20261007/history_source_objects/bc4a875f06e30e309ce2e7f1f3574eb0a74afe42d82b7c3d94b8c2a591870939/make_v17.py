import json, shutil
from pathlib import Path

s=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_program_dream_v16")
d=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_program_dream_v17")
d.mkdir(exist_ok=True)
for name in ("caps","runner.py","master.py","master_local.py","master_cloud.py","replay_v14.py","search_core.py","protocol.py","README_V14.md","CAPSULE_CONTRACT_V14.json"):
    src=s/name; dst=d/name
    if src.is_dir(): shutil.copytree(src,dst,dirs_exist_ok=True)
    else: shutil.copy2(src,dst)
r=(d/"runner.py").read_text(encoding="utf-8").replace("POLICY_SELECTION_V14.json","POLICY_SELECTION_V17.json").replace("POLICY_SELECTION_V16.json","POLICY_SELECTION_V17.json").replace("strict_program_dream_result_v16","strict_program_dream_result_v17")
(d/"runner.py").write_text(r,encoding="utf-8")
for name in ("master.py","master_local.py"):
    p=d/name; p.write_text(p.read_text(encoding="utf-8").replace("strict_program_dream_v16","strict_program_dream_v17"),encoding="utf-8")
pol={"schema":"dream_rsi_replay_policy_selection_v17","status":"EXPLICIT_BRANCH_POLICY","selected_policy":"cost_aware","source_policy":"POLICY_SELECTION_V14.json","selection_reason":"V16 dual-worst still selected the same final feature path; V17 tests a genuinely different low-cost structural path with dual-target floor retained","selection_uses_outer_labels":False,"query_labels_loaded":False,"unknown_actions_fabricated":False,"cross_world_rewards_mixed":False,"candidate_zip_created":False,"official_score":None}
(d/"POLICY_SELECTION_V17.json").write_text(json.dumps(pol,indent=2),encoding="utf-8")
print(d)
