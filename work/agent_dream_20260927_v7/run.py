from pathlib import Path
import history
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
if __name__=='__main__':
    requests=[HERE/f'R23_REQUEST_{f}_260927.json' for f in ('dev0','dev1')]
    result=history.execute_group(REPO,requests,HERE/'runs/r23',execute=True)
    print(result['status'])
