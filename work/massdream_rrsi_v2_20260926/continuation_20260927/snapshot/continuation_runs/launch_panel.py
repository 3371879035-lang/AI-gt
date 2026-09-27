from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'work/massdream_rrsi_v2_20260926'
sys.path.insert(0,str(HERE))
from isolated_execution import run_jobs
from calibration_experiment import teacher_cache
# No confirmation labels or predictions are accessed by this driver.
teacher_cache('dev2')
specs=json.loads((ROOT/'continuation_runs/PANEL_FROZEN.json').read_text())['recipes']
jobs=[{'id':s['id']+'_'+f,'argv':[sys.executable,'-u',str(HERE/'calibration_experiment.py'),'fit','--fold',f,'--spec',str(ROOT/'continuation_runs/specs'/f'{s["id"]}.json')]} for s in specs for f in ['dev0','dev1','dev2']]
r=run_jobs(jobs,HERE,ROOT/'continuation_runs/panel_execution',max_workers=2,timeout_seconds=600)
print(json.dumps({'completed':sum(j['status']=='completed' for j in r['jobs']),'jobs':len(jobs),'peak':r['peak_workers'],'seconds':r['wall_seconds']}),flush=True)
