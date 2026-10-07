"""One read-only observation of recorded own children and aggregate resources."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from datetime import datetime, timezone

base = Path(__file__).resolve().parent
receipt_path = base / "ROOT_INITIAL_LIVE_OBSERVATION.json"
assert not receipt_path.exists(), "Do not overwrite or repeat this initial observation"
config = json.loads((base / "RUNTIME_CONFIG.json").read_text("utf-8-sig"))
latest = json.loads((Path(config["run_directory"]) / "LATEST.json").read_text("utf-8-sig"))
raw = Path(latest["path"]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == latest["sha256"]
snap = json.loads(raw)
state = snap["state"]
managed = list(state["managed"].values())
items = [dict(chain_id=x["chain_id"], kind=x["kind"], identity=x["identity"], output_dir=x["output_dir"], launch_dir=x["launch_dir"]) for x in managed]
assert len(items) == 8 and all(x["kind"] == "worker" for x in items)
remote_ref = config["transport"]["task_remote"]
assert hashlib.sha256(Path(remote_ref["path"]).read_bytes()).hexdigest() == remote_ref["sha256"]
spec = importlib.util.spec_from_file_location("root_own_remote_observer", remote_ref["path"])
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
source = '''import json,psutil,subprocess
from pathlib import Path
rows=[]
for item in ''' + repr(items) + ''':
 ident=item['identity'];out=Path(item['output_dir']);row={'chain_id':item['chain_id'],'pid':ident['pid']}
 try:
  p=psutil.Process(ident['pid'])
  if p.create_time()!=ident['create_time']:row['identity_status']='PID_reused'
  elif p.exe()!=ident['executable']:row['identity_status']='executable_mismatch'
  elif p.cmdline()!=ident['argv']:row['identity_status']='argv_mismatch'
  else:row.update(identity_status='own_identity_exact',alive=p.is_running() and p.status()!=psutil.STATUS_ZOMBIE)
 except psutil.NoSuchProcess:row.update(identity_status='confirmed_absent',alive=False)
 except psutil.Error as e:row.update(identity_status='unknown',identity_error=type(e).__name__)
 row['failed_exists']=(out/'FAILED.json').exists();row['result_exists']=(out/'RESULT.json').exists()
 row['saved_update_lower_bound']=max([int(p.stem.split('_')[1]) for p in out.glob('step_*_FIT_statistics.json')]+[0])
 if row['failed_exists']:row['failure']=json.loads((out/'FAILED.json').read_text())
 if not row.get('alive') and not row['result_exists']:
  log=Path(item['launch_dir'])/'stdout.log';row['log_tail']=log.read_text(errors='replace')[-2000:] if log.exists() else None
 rows.append(row)
gpu=subprocess.run(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
print(json.dumps({'workers':rows,'cpu_percent_sample':psutil.cpu_percent(interval=.5),'free_RAM_GiB':psutil.virtual_memory().available/2**30,'GPU_aggregate':gpu.stdout.strip(),'GPU_aggregate_error':gpu.stderr.strip()}))
'''
capture = io.StringIO()
with contextlib.redirect_stdout(capture):
    response = remote.run(config["transport"]["remote_python"] + " -X utf8 -B -", script=source, timeout=30)
observed = json.loads(response.decode("utf-8"))
receipt = dict(schema="root_initial_warm_live_observation_v1", at_utc=datetime.now(timezone.utc).isoformat(), snapshot=latest,
               source_identity=state["controller_own_identity"], remote_observation=observed, query_truth_reads=0,
               model_constructions=0, optimizer_updates_executed_by_observer=0, no_process_enumeration=True)
with receipt_path.open("x", encoding="utf-8") as f:
    json.dump(receipt, f, ensure_ascii=False, indent=2)
print(json.dumps(receipt, ensure_ascii=False))
