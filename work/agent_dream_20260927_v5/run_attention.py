from pathlib import Path
import history
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
if __name__=='__main__':
    requests=[HERE/f'R21_REQUEST_{f}_{s}.json' for f in ('dev0','dev1') for s in (260927,260928)]
    r=history.execute_group(REPO,requests,HERE/'runs/r21',execute=True)
    print(r['status'])
