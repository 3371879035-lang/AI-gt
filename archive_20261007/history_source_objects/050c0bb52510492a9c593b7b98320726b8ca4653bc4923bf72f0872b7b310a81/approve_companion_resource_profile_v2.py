"""Finite samegraph budget with >30percent measured peak margin, no fits."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE.json'
assert sha(old)=='55ad42d58ee66247b6aec900ab50ac5ecff11d9aae6bb52b253045a08f2538cb'
v=json.loads(old.read_text('utf-8'));peak=max(x['peak_rss_gib'] for x in v['measured_fit_peak_rss'])
assert .7>=peak*1.30
for rel,h in v['evidence_sha256'].items():assert sha(R/rel)==h
v.update(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),previous_profile_sha256=sha(old),worker_budget_gib=.7,observed_peak_margin_ratio=.7/peak-1,revision_reason='Two actually completed samegraph peaks .521/.536GiB. .7GiB includes >30percent margin. Prior.9GiB perlearner requires1.8GiB spare and still serializes two workers at current1.6GiB usable spare. This is finite bounded samegraph engineering admission; runtimeguard5 remains mandatory.')
v['admission_contract']['unmaterialized_memory_gib']='For each verified live owned child: max(0,.7-current_RSS_gib); unlaunched reservations use full .7GiB budget'
v['admission_contract']['new_worker_condition']='available_gib - outstanding_unmaterialized_memory_gib - .7 >=5 AND available_gib>=5.9 AND all_machine_busy_cores+outstanding_native_reservations+1<=20'
v['limitations'].append('A budget with measured margin is not a hard RSS upper bound. Only samegraph fixed26, no other newgraph admitted under.7; no claim twenty such workers fit in present RAM.')
p=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V2.json';p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps(dict(path=str(p),sha256=sha(p),margin_ratio=v['observed_peak_margin_ratio'])))
