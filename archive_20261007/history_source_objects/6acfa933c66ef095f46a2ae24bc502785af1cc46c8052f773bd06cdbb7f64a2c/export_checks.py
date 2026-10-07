import numpy as np

def assert_new_prediction(pred,previous):
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid predictions')
    if any(a.shape==pred.shape and np.allclose(a,pred,rtol=0,atol=1e-8) for a in previous):raise ValueError('Numerically duplicates an existing submission')
def assemble_fields(rows,iron,expected_ids):
    if [row[0] for row in rows]!=list(expected_ids) or len(rows)!=len(iron):raise ValueError('Sample order differs')
    if not np.isfinite(iron).all() or (iron<=0).any():raise ValueError('Invalid Iron')
    return [[row[0],f'{v:.10f}',row[2]] for row,v in zip(rows,iron)]
def assert_feature_rows(x,names):
    if x.ndim!=2 or x.shape[1]!=len(names) or len(set(names))!=len(names) or not np.isfinite(x).all():raise ValueError('Invalid features')
