"""Audit the supplied official release without publishing its raw data."""
from pathlib import Path
import argparse,hashlib,json,platform,sys
import numpy as np
from core import read_rows,seconds,numeric

def audit(data,out):
    root=Path(data);results={'files':{},'duplicate_source_copies':{},'findings':[]}
    for sub in ['train/train_samples.csv','test/test_a_samples.csv','test/test_b_samples.csv','test/test_c_samples.csv',
                'train/operation_hourly.csv','train/burden_change.csv','train/tap_history_train.csv']:
        path=root/sub;rows=read_rows(path);cols=list(rows[0]);record={'rows':len(rows),'columns':cols,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        key=next((c for c in ['reference_time','clock','cal_time'] if c in cols),None)
        if key:
            ts=seconds([r[key] for r in rows]);record.update(time_min=min(r[key] for r in rows),time_max=max(r[key] for r in rows),
                sorted_by_time=bool((np.diff(ts)>=0).all()),duplicate_timestamps=int(len(ts)-len(set(ts))))
        if 'sample_id' in cols:
            ids=[r['sample_id'] for r in rows];record['unique_sample_ids']=len(set(ids));assert len(ids)==len(set(ids))
        numcols=[c for c in cols if c not in ['sample_id','reference_time','tap_end_time','clock','cal_time']]
        arr=numeric(rows,numcols)
        record['missing_by_numeric_column']={c:int(np.isnan(arr[:,i]).sum()) for i,c in enumerate(numcols)}
        record['zero_by_numeric_column']={c:int((arr[:,i]==0).sum()) for i,c in enumerate(numcols)}
        results['files'][sub]=record
    for name in ['operation_hourly.csv','burden_change.csv','tap_history_train.csv','data_dictionary.xlsx']:
        same=(root/'train'/name).read_bytes()==(root/'test'/name).read_bytes()
        results['duplicate_source_copies'][name]=same
        if not same: raise ValueError('Source copies differ: '+name)
    train=read_rows(root/'train/train_samples.csv');history=read_rows(root/'train/tap_history_train.csv')
    H={r['sample_id']:r for r in history}
    delta=[]
    for r in train:
        h=H[r['sample_id']]
        assert float(h['tap_iron'])==float(r['tap_iron']) and float(h['tap_time_len'])==float(r['tap_time_len'])
        duration=(seconds([h['tap_end_time']])[0]-seconds([h['reference_time']])[0])/60
        delta.append(duration-float(h['tap_time_len']))
    results['history_target_equality']=True
    results['end_time_minus_duration_max_absolute_difference_min']=float(np.abs(delta).max())
    op=read_rows(root/'train/operation_hourly.csv');cols=[c for c in op[0] if c!='clock'];a=numeric(op,cols)
    results['all_process_fields_zero_rows']=int((a==0).all(1).sum())
    results['low_blast_lt_1000_rows']=int((a[:,cols.index('air_volume')]<1000).sum())
    results['findings']=[
      'Excel Summary/PackageFiles contain stale two-stage metadata (657/548). Actual test_a has 335 December rows; use the three-stage README/current official website.',
      'test_b/test_c are already present in this release, but neither file is used in initial feature construction, fitting or prediction.',
      'History contains labels only for the 2,754 training taps; validation histories are frozen at calendar month start and completed by that cutoff.',
      'Hourly interval semantics are not fully specified; use the conservative clock+1h availability policy.',
      'Zero process values are preserved with a low-blast indicator, not silently treated as missing.',
      'Raw source files are excluded from the deliverable engineering archive.'
    ]
    results['environment']={'python':sys.version,'platform':platform.platform()}
    for name in ['numpy','catboost','lightgbm','scipy','sklearn','torch']:
        try:
            mod=__import__(name);results['environment'][name]=mod.__version__
        except ImportError:
            results['environment'][name]='not installed (optional for final inference)'
    Path(out).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Audited',len(results['files']),'CSV files; zero rows:',results['all_process_fields_zero_rows'])
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='audit.json');a=p.parse_args();audit(a.data,a.out)
