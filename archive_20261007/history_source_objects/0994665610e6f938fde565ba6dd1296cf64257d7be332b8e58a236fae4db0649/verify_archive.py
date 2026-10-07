"""Verify ZIP bytes and all saved scores without using any original-host paths."""
import sys,zipfile,json,hashlib,io
from pathlib import Path
import numpy as np
import pandas as pd

def verify(path):
    prefix='work/massdream_rrsi_v2_20260926/runs/cpu_v2_01/'
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('PACKAGE_MANIFEST.json'))
        assert z.testzip() is None
        for name,digest in manifest['sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
        samples=pd.read_csv(io.BytesIO(z.read('work/v20y_final_20260926/data/train_samples.csv')))
        y=samples[['tap_iron','tap_time_len']].to_numpy(float)
        jobs=folds=0
        for name in z.namelist():
            if not name.startswith(prefix) or '/jobs/' not in name or not name.endswith('/result.json'):continue
            record=json.loads(z.read(name))
            if record['status']!='completed':continue
            jobs+=1; ys=[];bs=[];ps=[]
            for fold in record['folds']:
                base=np.load(io.BytesIO(z.read(prefix+'baseline/'+fold['fold']+'.npz')))
                pred_name=str(Path(name).parent/f'{fold["fold"]}.npz').replace('\\','/')
                pred=np.load(io.BytesIO(z.read(pred_name)))
                np.testing.assert_array_equal(pred['valid'],base['valid'])
                truth=y[pred['valid']];prediction=pred['pred'];baseline=base['pred']
                assert np.isfinite(prediction).all() and (prediction>0).all()
                difference=50*((abs(truth-baseline).sum(0)-abs(truth-prediction).sum(0))/abs(truth).sum(0))
                np.testing.assert_allclose([*difference,difference.sum()],
                    [fold['outcome']['delta_iron'],fold['outcome']['delta_time'],fold['outcome']['delta_score']],rtol=0,atol=1e-10)
                folds+=1;ys.append(truth);bs.append(baseline);ps.append(prediction)
            yy,bb,pp=map(np.concatenate,(ys,bs,ps))
            d=50*(abs(yy-bb).sum(0)-abs(yy-pp).sum(0))/abs(yy).sum(0)
            np.testing.assert_allclose([*d,d.sum()],[record['outcome']['delta_iron'],record['outcome']['delta_time'],record['outcome']['delta_score']],rtol=0,atol=1e-10)
    result={'passed':True,'payload_files':len(manifest['sha256']),'completed_jobs_recomputed':jobs,
            'candidate_folds_recomputed':folds,'original_host_files_read':False,
            'archive_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    print(json.dumps(result,ensure_ascii=False,indent=2));return result

if __name__=='__main__':verify(sys.argv[1])
