"""Direct inference from the freshly cold-trained Iron model, with input controls."""
from pathlib import Path
import importlib.util,json,sys,time
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parent
paths=json.loads((ROOT/'paths.json').read_text(encoding='utf-8-sig'))
code=Path(paths['code'])/'iron_pipeline'
sys.path.insert(0,str(code))
import v20y_model
model_path=ROOT/'full_work'/'cold_model'/'V20Y.joblib'
if not model_path.exists():
    model_path=ROOT/'full_work'/'cold_model'/'pipeline.joblib'
assert model_path.exists(), 'Actual cold-trained model absent'
model=joblib.load(model_path)
q=v20y_model.read_test(ROOT/'data')
base=model.predict(q)
renamed=q.copy();renamed['sample_id']=['audit_'+str(i) for i in range(len(q))]
rename_pred=model.predict(renamed)
pert=q.iloc[:1].copy();pert['air_volume']=pert['air_volume']*1.01
pert_pred=model.predict(pert)
single=model.predict(q.iloc[:1])
rep={'model':str(model_path),'rows':len(q),'id_rename_max_abs_delta':float(np.abs(base[:,0]-rename_pred[:,0]).max()),
 'input_perturb_iron_abs_delta':float(abs(pert_pred[0,0]-base[0,0])),
 'single_vs_batch_iron_max_abs_delta':float(np.abs(single[:,0]-base[:1,0]).max()),
 'id_invariance':bool(np.array_equal(base[:,0],rename_pred[:,0])),
 'input_sensitive':bool(abs(pert_pred[0,0]-base[0,0])>1e-6),
 'single_vs_batch':bool(np.allclose(single[:,0],base[:1,0],atol=1e-9,rtol=0)),
 'finished':time.time()}
rep['passed']=rep['id_invariance'] and rep['input_sensitive'] and rep['single_vs_batch']
(ROOT/'evidence'/'new_iron_input_probe.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(rep,ensure_ascii=False,indent=2))
raise SystemExit(0 if rep['passed'] else 1)
