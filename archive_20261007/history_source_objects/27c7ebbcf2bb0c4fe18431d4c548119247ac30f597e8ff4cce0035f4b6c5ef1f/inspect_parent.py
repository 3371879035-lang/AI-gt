"""Read-only CPU schema inspection; no legacy worker/driver import."""
import json
from pathlib import Path
import torch

torch.set_num_threads(2)
base=Path(__file__).resolve().parent.parent
p=json.loads((base/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json').read_text(encoding='utf-8'))
s=torch.load(p['warm_parent_boundaries'][0]['local_terminal_checkpoint']['path'],map_location='cpu',weights_only=False)
z=s['session']
print(json.dumps({
 'torch':torch.__version__,'cuda_initialized':torch.cuda.is_initialized(),
 'parent_keys':list(s),'session_keys':list(z),'session_step':z['step'],
 'parent_binding':z['binding'],'runtime_keys':list(s['runtime_state']),
 'optimizer_groups':z['optimizer']['param_groups'],
 'optimizer_states':{str(k):{'fields':list(v),'step':float(v['step']),'exp_avg_shape':list(v['exp_avg'].shape)} for k,v in z['optimizer']['state'].items()},
 'parent_cuda_rng_count':len(z['rng']['torch_cuda']),
 'parent_row_rng_shape':list(z['row_rng'].shape),
 'ledger':s['ledger'],
},ensure_ascii=False,indent=2))
