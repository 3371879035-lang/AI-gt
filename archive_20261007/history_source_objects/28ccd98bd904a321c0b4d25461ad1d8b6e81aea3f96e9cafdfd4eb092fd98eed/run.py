"""One bounded resource-adaptive group, no new daemon or paid API."""
from pathlib import Path
import json
import history
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
if __name__=='__main__':
    result=history.execute_group(REPO,[HERE/f'R20_REQUEST_{f}.json' for f in ('dev0','dev1')],HERE/'runs/r20',execute=True)
    print(json.dumps(dict(status=result['status'],jobs=len(result['scheduler_jobs'])),ensure_ascii=False))
