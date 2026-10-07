from pathlib import Path
import history
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
if __name__=='__main__':
    requests=[HERE/f'R22_REQUEST_{f}_{s}.json' for f in ('dev0','dev1') for s in (260927,260928)]
    result=history.execute_group(REPO,requests,HERE/'runs/r22',execute=True)
    print(result['status'])
