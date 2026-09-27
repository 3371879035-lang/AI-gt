"""One shared, resource-limited queue for all frozen fold/seed requests."""
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
s=importlib.util.spec_from_file_location('_v2_dispatcher',HERE.parent/'agent_dream_20260927_v2/dispatcher.py')
d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
if __name__=='__main__':
    result=d.execute_group(REPO,sorted(HERE.glob('R17_REQUEST_*.json')),[],HERE/'runs/r17',execute=True)
    print(json.dumps(dict(status=result['status'],jobs=len(result['scheduler_jobs']))))
