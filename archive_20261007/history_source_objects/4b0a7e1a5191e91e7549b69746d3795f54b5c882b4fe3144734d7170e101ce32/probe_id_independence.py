import csv,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent; P=json.loads((A/'paths.json').read_text('utf-8'));C=Path(P['package'])/'AIC-2026-53177580-代码工程'
D=A/'probe_renamed_ids';D.mkdir(exist_ok=False)
for name in ['train_samples.csv','train_features.csv']:shutil.copyfile(A/'data'/name,D/name)
for name in ['test_samples.csv','test_features.csv']:
    with (A/'data'/name).open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;data=list(r)
    for i,row in enumerate(data):row['sample_id']=f'AUDITOR_FRESH_ID_{i:04d}'
    with (D/name).open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(data)
env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONUTF8='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(A/'guard'),COLD_AUDIT_ROOT=str(A),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
argv=[sys.executable,'-X','utf8','-B',str(C/'e235_warm_expert/run_requested_e235.py'),'--kit',str(C/'e235_warm_expert'),'--data',str(D),'--out',str(A/'probe_renamed_output')]
with (A/'logs/id_independence.log').open('w',encoding='utf-8') as log:p=subprocess.run(argv,env=env,cwd=C,stdout=log,stderr=subprocess.STDOUT)
def pred(path):
    with path.open(encoding='utf-8-sig',newline='') as f:r=list(csv.reader(f))[1:]
    return [x[0] for x in r],np.array([[float(x[1]),float(x[2])] for x in r])
assert p.returncode==0
ids,q=pred(A/'probe_renamed_output/result.csv'); _,ref=pred(A/'frozen_inference/e235/result.csv')
result={'argv':argv,'returncode':p.returncode,'renamed_ids_preserved':ids==[f'AUDITOR_FRESH_ID_{i:04d}' for i in range(322)],'predictions_bit_identical':np.array_equal(q,ref),'max_abs_diff':float(abs(q-ref).max()),'scope':'E235 model inference only; not a claim about the frozen median cache.'}
assert result['renamed_ids_preserved'] and result['predictions_bit_identical']
(A/'evidence/ID_INDEPENDENCE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8');print(json.dumps(result,ensure_ascii=False))
