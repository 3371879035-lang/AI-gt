"""Optional real-release checks: set AIC_DATA_DIR to the official data directory."""
import csv,os,shutil
from pathlib import Path
import numpy as np
import pytest
from features import build_features
from core import read_rows,seconds

@pytest.mark.skipif(not os.environ.get('AIC_DATA_DIR'),reason='Set AIC_DATA_DIR for real-data integration test')
def test_future_process_and_burden_mutation_cannot_change_past(tmp_path):
    root=Path(os.environ['AIC_DATA_DIR']);shutil.copytree(root,tmp_path/'data');copy=tmp_path/'data'
    X,_,t,_,_=build_features(root)
    cutoff=seconds(['2024-09-15 00:00:00'])[0]
    for file,timefield in [('operation_hourly.csv','clock'),('burden_change.csv','cal_time')]:
        path=copy/'train'/file;rows=read_rows(path);columns=list(rows[0])
        for r in rows:
            if seconds([r[timefield]])[0]>cutoff:
                for c in columns:
                    if c!=timefield:r[c]='999999'
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
    changed,_,_,_,_=build_features(copy)
    np.testing.assert_allclose(X[t<=cutoff],changed[t<=cutoff],rtol=0,atol=0,equal_nan=True)
