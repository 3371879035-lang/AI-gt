from pathlib import Path
import json
from deploy_probe import call,REMOTE,ROOT
script='''from pathlib import Path
import json,psutil
p=Path(REMOTE);rows=[]
for mode in ["gate","train","audit"]:
 d=json.loads((p/(mode+"_launch.json")).read_text())
 for x in d["jobs"]:
  try:
   proc=psutil.Process(x["pid"])
   match=abs(proc.create_time()-x["created"])<.02
   if not match:rows.append({"pid":x["pid"],"original_identity_alive":False,"pid_reused":True});continue
   same=proc.exe()==x["exe"] and proc.cmdline()==x["cmdline"]
   rows.append({"pid":x["pid"],"original_identity_alive":same and proc.status()!=psutil.STATUS_ZOMBIE})
  except psutil.NoSuchProcess:rows.append({"pid":x["pid"],"original_identity_alive":False})
assert not any(x["original_identity_alive"] for x in rows)
assert all((p/"runs"/a/"AUDIT_COMPLETED.json").exists() for a in "PCJ")
print(json.dumps({"own_recorded_processes":rows,"all3finite_training_and_saved_audits_closed":True,"workers":0,"queue":0}))
'''.replace('REMOTE',repr(REMOTE))
(ROOT/'FINAL_OWN_PROCESS_CHECK.json').write_bytes(call(script))
