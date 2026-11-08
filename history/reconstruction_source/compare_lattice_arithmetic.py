"""Compare completed label-trained lattice variants with the original result."""
import runtime
from runtime import XT,TEST
from pathlib import Path
import numpy as np,pandas as pd,json,joblib

if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102');out=root/'lattice_arithmetic'
    records=json.loads((out/'completed.json').read_text('utf-8'))['retained']
    model=joblib.load(root/'whitening_refit/model.joblib');predictions=[]
    for row in records:
        model.group=joblib.load(Path(row['directory'])/'lattice.joblib')
        predictions.append(model.predict(XT))
    reference=pd.read_csv(Path(__file__).parent/'reference_c17.csv',dtype=str);gold=reference.iloc[:,1:].astype(float).to_numpy()
    results=[]
    for row,p in zip(records,predictions):
        d=p-gold;directory=Path(row['directory'])
        pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(directory/'result.csv',index=False,float_format='%.10f',lineterminator='\n')
        result=dict(configuration=row['configuration'],directory=str(directory),
            iron_mean=float(abs(d[:,0]).mean()),iron_max=float(abs(d[:,0]).max()),
            iron_exact=sum(f'{v:.10f}'==s for v,s in zip(p[:,0],reference.iloc[:,1])),
            time_mean_seconds=float(abs(d[:,1]).mean()*60))
        results.append(result)
    results.sort(key=lambda v:v['iron_mean'])
    (out/'comparison.json').write_text(json.dumps(results,indent=2),'utf-8');print(json.dumps(results,indent=2))
