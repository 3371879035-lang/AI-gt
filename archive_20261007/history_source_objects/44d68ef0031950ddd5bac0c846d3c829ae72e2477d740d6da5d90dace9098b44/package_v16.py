import hashlib, json, tarfile, time
from pathlib import Path

b = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_program_dream_v16")
names = ["runner.py", "replay_v14.py", "search_core.py", "protocol.py", "master.py", "master_local.py", "master_cloud.py", "POLICY_SELECTION_V16.json"]
sources = {n: hashlib.sha256((b/n).read_bytes()).hexdigest() for n in names}
caps = {f"dev{i}.npz": hashlib.sha256((b/"caps"/f"dev{i}.npz").read_bytes()).hexdigest() for i in range(3)}
adm = {"schema":"strict_program_dream_v16_admission", "status":"ADMITTED_FOR_REAL_RUN", "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sources":sources, "capsules":caps, "query_labels_loaded":False, "outer_labels_uploaded":False, "unknown_actions_fabricated":False, "workers":10, "threads_per_worker":2, "effective_threads":20, "cloud_workers":8, "cloud_threads_per_worker":2, "candidate_zip_created":False, "official_score":None}
(b/"ADMISSION_V16.json").write_text(json.dumps(adm, indent=2), encoding="utf-8")
tar = b/"v16_upload.tar.gz"
t = tarfile.open(tar, "w:gz")
for n in names + ["ADMISSION_V16.json"]: t.add(b/n, arcname=n)
for i in range(3): t.add(b/"caps"/f"dev{i}.npz", arcname=f"caps/dev{i}.npz")
t.close()
print(hashlib.sha256(tar.read_bytes()).hexdigest())
