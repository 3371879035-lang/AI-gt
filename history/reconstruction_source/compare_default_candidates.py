"""Predict and compare candidates only after complete training-log searches."""
import runtime
from runtime import ROOT, XT, TEST
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd
import numpy as np


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('searches',nargs='+',type=Path)
    args=parser.parse_args()
    rows=[]; generated=[]
    model=joblib.load(ROOT/'model/model.joblib')
    baseline=model.base.predict(XT)
    g=model.group.predict(XT)-model.time.predict(XT)
    h=model.curvature.predict(XT)
    for search in args.searches:
        completed=json.loads((search/'completed.json').read_text('utf-8'))
        for record in completed['retained']:
            directory=Path(record['directory'])
            model.cubic=joblib.load(directory/'cubic.joblib')
            prediction=baseline*np.exp(np.c_[.57*g-3*h,1.5*g-.5*model.cubic.predict(XT)])
            if not generated:
                assert np.array_equal(prediction,model.predict(XT))
            pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=prediction[:,0],
                              pred_tap_time_len=prediction[:,1])).to_csv(
                directory/'result.csv',index=False,float_format='%.10f',lineterminator='\n')
            generated.append((directory,record))
    reference=pd.read_csv(ROOT/'reference_c17.csv')
    assert reference.sample_id.tolist()==TEST.sample_id.tolist()
    truth=reference.iloc[:,1:].to_numpy()
    for directory,record in generated:
        prediction=pd.read_csv(directory/'result.csv').iloc[:,1:].to_numpy()
        delta=prediction-truth
        result=dict(candidate=str(directory),max_log_error=record['max_log_error'],
                    mean_abs_time_seconds=float(60*np.abs(delta[:,1]).mean()),
                    max_abs_time_seconds=float(60*np.abs(delta[:,1]).max()),
                    equal_10dp=[sum(f'{p:.10f}'==f'{q:.10f}' for p,q in zip(prediction[:,j],truth[:,j])) for j in range(2)])
        pd.DataFrame(dict(sample_id=reference.sample_id,original_iron=truth[:,0],predicted_iron=prediction[:,0],
                          iron_difference=delta[:,0],original_time=truth[:,1],predicted_time=prediction[:,1],
                          time_difference=delta[:,1])).to_csv(directory/'comparison.csv',index=False)
        (directory/'comparison.json').write_text(json.dumps(result,indent=2),'utf-8')
        rows.append(result)
    print(json.dumps(sorted(rows,key=lambda r:r['mean_abs_time_seconds']),indent=2),flush=True)
