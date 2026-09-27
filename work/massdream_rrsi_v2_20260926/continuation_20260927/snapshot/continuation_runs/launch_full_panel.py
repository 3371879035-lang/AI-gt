from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'work/massdream_rrsi_v2_20260926'
sys.path.insert(0,str(HERE))
from isolated_execution import run_jobs
cache_jobs=[{'id':'full_cache_'+f,'argv':[sys.executable,'-u',str(HERE/'full_teacher_round.py'),'cache','--fold',f]} for f in ['dev0','dev1','dev2']]
a=run_jobs(cache_jobs,HERE,ROOT/'continuation_runs/full_cache_execution',max_workers=2,timeout_seconds=600)
if any(x['status']!='completed' for x in a['jobs']):raise RuntimeError('Cache incomplete')
specs=json.loads((ROOT/'continuation_runs/FULL_PANEL_FROZEN.json').read_text())['recipes']
jobs=[{'id':s['id']+'_'+f,'argv':[sys.executable,'-u',str(HERE/'full_teacher_round.py'),'fit','--fold',f,'--spec',str(ROOT/'continuation_runs/specs'/f'{s["id"]}.json')]} for s in specs for f in ['dev0','dev1','dev2']]
b=run_jobs(jobs,HERE,ROOT/'continuation_runs/full_panel_execution',max_workers=2,timeout_seconds=600)
print(json.dumps({'completed':sum(x['status']=='completed' for x in b['jobs']),'new_inner_full_teacher_fits':9,'calibration_fold_evaluations':len(jobs),'wall':a['wall_seconds']+b['wall_seconds']}),flush=True)
