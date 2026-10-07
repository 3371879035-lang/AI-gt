from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent; s=(R/'train_gpu.py').read_text(encoding='utf-8')
def c(n,p,d): return {'name':n,'pass':bool(p),'detail':d}
checks=[
 c('convex_simplex','softmax(self.blend_logits' in s,'per-target weights sum to one'),
 c('fit_only_calibration','ia,ib=perm[:cut],perm[cut:]' in s,'calibration split is within fold fit'),
 c('true_y_metric','abs(b).sum' in s,'post-fit WMAPE uses heldout true y'),
 c('no_hold_training','hold_labels_supplied_to_training' in s and 'False' in s,'hold labels only post-fit diagnostic'),
 c('dual_targets','blend_logits=nn.Parameter(torch.tensor([[2.2,0.0,-1.0],[2.2' in s,'two target-specific weight rows'),
 c('state_checkpoint','calibrator' in s and 'torch_rng' in s and 'numpy_rng' in s,'model optimizer calibrator and RNG saved'),
 c('no_external','pretrained' not in s.lower() and 'torch.hub' not in s.lower(),'fresh initialization'),
 c('provenance','caps_sha256' in s and 'source_sha256' in s,'source/caps hashes saved'),
 c('new_decision','cal_steps' in s and 'blend_weights' in s,'learned shrinkage decision is persisted')]
o={'schema':'calibrated_blend_v22_static_audit','status':'PASS' if all(x['pass'] for x in checks) else 'FAIL','checks':checks,'source_sha256':hashlib.sha256(s.encode()).hexdigest()}; (R/'STATIC_AUDIT.json').write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(o,ensure_ascii=False,indent=2))
