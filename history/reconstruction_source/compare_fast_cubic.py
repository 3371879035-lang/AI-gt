"""Compare already-written candidate CSVs outside the numeric training worker."""
from pathlib import Path
from decimal import Decimal
import csv,json,argparse

ROOT=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))[1:]

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args()
    out=ROOT/args.directory;records=json.loads((out/'completed.json').read_text('utf-8'))['retained']
    reference=read(Path('D:/AI钢铁/round17_retrained_log_constraints/reference_c17.csv'));rows=[]
    for record in records:
        d=Path(record['directory']);pred=read(d/'result.csv');assert [r[0] for r in pred]==[r[0] for r in reference]
        errors=[[abs(Decimal(a[j])-Decimal(b[j])) for a,b in zip(pred,reference)] for j in [1,2]]
        row=dict(directory=str(d),configuration=record['configuration'],log_errors=record['log_errors'],
            mean_iron=str(sum(errors[0])/548),max_iron=str(max(errors[0])),
            mean_time_seconds=str(sum(errors[1])/548*60),max_time_seconds=str(max(errors[1])*60),
            exact=[sum(v==0 for v in e) for e in errors],both_exact=sum(a==b==0 for a,b in zip(*errors)))
        (d/'comparison.json').write_text(json.dumps(row,indent=2),'utf-8');rows.append(row)
    rows.sort(key=lambda r:Decimal(r['mean_time_seconds']))
    (out/'comparison.json').write_text(json.dumps(rows,indent=2),'utf-8')
    print(json.dumps(rows[:8],indent=2))
