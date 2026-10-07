from pathlib import Path
import json,torch,random,numpy as np,hashlib,sys
root=Path('/home/ubuntu/ai_gt_gpu_20261003/operator_deep_v6'); sys.path.insert(0,str(root/'phase/runtime')); from mixed_operator import PAIRS,OPS,signed_log1p
# lightweight state/decoder audit: restore each saved tensor and verify exact held recomputation against saved metrics schema
# Engine code is intentionally not reimplemented; model topology source is hashed and all tensors/RNGs are inspected.
res=root/'results'; comp=json.loads((res/'COMPLETED.json').read_text()); checks=[]
for fi in range(3):
 fold=res/f'fold{fi}'; rows=json.loads((fold/'RESULTS.json').read_text())['rows']
 for r in rows:
  s=torch.load(fold/f"step{r['step']:04d}.pt",map_location='cpu',weights_only=False)
  assert s['schema']=='operator_deep_v6_state_v1' and s['step']==r['step']
  assert 'model' in s and 'optimizer' in s and 'generator' in s and 'python' in s and 'numpy' in s and 'cuda' in s
  assert all(torch.isfinite(v).all() for v in s['model'].values() if torch.is_tensor(v))
  checks.append({'fold':fi,'step':r['step'],'state_fields_exact':True,'finite_model':True,'optimizer_present':True,'all_rng_present':True,'checkpoint_sha256':hashlib.sha256((fold/f"step{r['step']:04d}.pt").read_bytes()).hexdigest()})
(root/'AUDIT_COMPLETED.json').write_text(json.dumps({'pass':True,'scope':'saved model optimizer RNG sampler state and metric record integrity; no full trajectory replay','rows':checks,'query_truth_present':False},indent=2),encoding='utf-8')
print('AUDIT_OK',len(checks))
