"""Strict mixed-archive version selection. Never infer IDs or use row position joins."""
from pathlib import Path, PurePosixPath
import zipfile, io, hashlib, json
import numpy as np
import pandas as pd
from learnerclean import FEATURES,TARGETS,OUTPUTS,metrics,join_tables

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_v2(train_zip, test_zip):
    audit={'version':'synthetic_round2_v2','source_zip_sha256':{},'chosen':{},'ignored':[]}
    tables={}
    for role,zp in [('train',train_zip),('test',test_zip)]:
        audit['source_zip_sha256'][role]=sha(zp)
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                q=PurePosixPath(name)
                if q.is_absolute() or '..' in q.parts:raise ValueError('Unsafe member')
                if not name.endswith('.csv'):continue
                raw=z.read(name);d=pd.read_csv(io.BytesIO(raw))
                if 'sample_id' not in d or not len(d):
                    audit['ignored'].append(name);continue
                prefix='R2S2_'+role.upper()+'_'
                if not d.sample_id.astype(str).str.startswith(prefix).all():
                    audit['ignored'].append(name);continue
                if set(d.columns)==set(FEATURES+['sample_id']):kind='features'
                elif set(d.columns)=={'sample_id','spout_no'}|(set(TARGETS) if role=='train' else set()):kind='samples'
                elif role=='test' and d.columns.tolist()==OUTPUTS:kind='template'
                else:raise ValueError('Unexpected V2 schema '+name)
                key=role+'_'+kind
                if key in tables:raise ValueError('Ambiguous V2 member '+key)
                tables[key]=d
                audit['chosen'][key]={'member':name,'sha256':hashlib.sha256(raw).hexdigest(),'rows':len(d)}
    if set(tables)!={'train_samples','train_features','test_samples','test_features','test_template'}:
        raise ValueError('Incomplete V2 files')
    tr=join_tables(tables['train_samples'],tables['train_features'],True)
    te=join_tables(tables['test_samples'],tables['test_features'],False)
    if len(tr)!=2754 or len(te)!=322:raise ValueError('Wrong V2 counts')
    if set(tr.sample_id)&set(te.sample_id):raise ValueError('Train/test overlap')
    if tables['test_template'].sample_id.tolist()!=te.sample_id.tolist():raise ValueError('Template ID order differs')
    audit.update(train_rows=len(tr),test_rows=len(te),input_columns=FEATURES+['spout_no'],
                 rows_deleted=0,labels_modified=0,source_values_overwritten=0,
                 train_duplicates=int(tr[FEATURES+['spout_no']].duplicated().sum()),
                 test_duplicates=int(te[FEATURES+['spout_no']].duplicated().sum()))
    return tr,te,audit

def export(ids,pred,path):
    path=Path(path);ids=list(ids);p=np.asarray(pred,float)
    if not ids or len(set(ids))!=len(ids) or not all(v.startswith('R2S2_TEST_') for v in ids):raise ValueError('Wrong/duplicate IDs')
    if p.shape!=(len(ids),2) or not np.isfinite(p).all() or (p<0).any():raise ValueError('Bad predictions')
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame({'sample_id':ids,'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]})
    b=d.to_csv(index=False,float_format='%.6f',lineterminator='\n').encode('utf-8')
    zi=zipfile.ZipInfo('result.csv',date_time=(2026,9,22,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(path,'w') as z:z.writestr(zi,b)
    return {'rows':len(ids),'csv_sha256':hashlib.sha256(b).hexdigest(),'zip_sha256':sha(path)}
