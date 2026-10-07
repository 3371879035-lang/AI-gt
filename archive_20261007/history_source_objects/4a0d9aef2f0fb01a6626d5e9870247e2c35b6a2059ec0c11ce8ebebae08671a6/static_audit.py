from pathlib import Path
import json, py_compile

ROOT=Path(__file__).resolve().parent
checks=[]
def c(n,ok,d): checks.append({'name':n,'status':'PASS' if ok else 'FAIL','detail':d})
for p in [ROOT/'dual_tower.py',ROOT/'review.py',ROOT/'run'/'model.joblib',ROOT/'run'/'optimizer.pt',ROOT/'run'/'RNG.json',ROOT/'run'/'MANIFEST.json']:
    c('exists:'+p.name,p.exists(),str(p))
try:
    py_compile.compile(str(ROOT/'dual_tower.py'),doraise=True); c('py_compile',True,'dual_tower.py')
except Exception as e: c('py_compile',False,repr(e))
t=(ROOT/'dual_tower.py').read_text(encoding='utf8')
c('fold_only_gate','hold_labels_supplied_to_training' in t,'manifest gate')
c('no_external_weights','torch.load' not in t and 'external_weights_used' in t,'no weight load')
c('dual_head','nn.Linear(32,2)' in t,'two target residual outputs')
out={'schema':'dual_tower_diag_v1_admission','status':'PASS' if all(x['status']=='PASS' for x in checks) else 'BLOCKED','checks':checks,'smoke_only':True,'candidate_zip_created':False}
(ROOT/'STATIC_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(out,ensure_ascii=False,indent=2))
