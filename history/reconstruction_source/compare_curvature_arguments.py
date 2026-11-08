"""Compare completed curvature fits; the reference enters only after prediction."""
import runtime
from runtime import XT,TEST
from pathlib import Path
from decimal import Decimal
import numpy as np,pandas as pd,json,joblib,csv

root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
out=root/'curvature_argument_order'
records=json.loads((out/'completed.json').read_text('utf-8'))['retained']
model=joblib.load(root/'formula_absolute_refit/model.joblib')
for row in records:
    directory=Path(row['directory']);model.curvature=joblib.load(directory/'curvature.joblib')
    p=model.predict(XT)
    pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(
        directory/'result.csv',index=False,float_format='%.10f',lineterminator='\n')
with (runtime.ROOT/'reference_c17.csv').open(encoding='utf-8-sig',newline='') as f:gold=list(csv.reader(f))[1:]
rows=[]
for row in records:
    directory=Path(row['directory'])
    with (directory/'result.csv').open(encoding='utf-8',newline='') as f:pred=list(csv.reader(f))[1:]
    assert [r[0] for r in pred]==[r[0] for r in gold]
    errors=[[abs(Decimal(a[j])-Decimal(b[j])) for a,b in zip(pred,gold)] for j in [1,2]]
    result=dict(directory=str(directory),configuration=row['configuration'],mean_iron=str(sum(errors[0])/548),
                max_iron=str(max(errors[0])),iron_equal=sum(e==0 for e in errors[0]),time_equal=sum(e==0 for e in errors[1]),
                both_equal=sum(a==b==0 for a,b in zip(*errors)))
    (directory/'comparison.json').write_text(json.dumps(result,indent=2),'utf-8');rows.append(result)
rows.sort(key=lambda r:Decimal(r['mean_iron']))
(out/'comparison.json').write_text(json.dumps(rows,indent=2),'utf-8')
print(json.dumps(rows[:7],indent=2))
