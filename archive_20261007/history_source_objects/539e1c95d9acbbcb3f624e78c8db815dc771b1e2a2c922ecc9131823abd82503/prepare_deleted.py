from pathlib import Path
import hashlib,json
import numpy as np,torch
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'self_influence_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=json.loads((SOURCE/'RESULT.json').read_text(encoding='utf8'))
p=Path(r['private_packet']['path']);assert sha(p)==r['private_packet']['sha256']
z=np.load(p,allow_pickle=False)
f=torch.load(ROOT.parent/'gpu_concept_probe/private_packets/FIT.pt',weights_only=False,map_location='cpu')
ids=[str(v) for v in z['ids']];assert ids==f['ids']
assert np.array_equal(z['category'],np.asarray(f['category']))
diff=float(np.max(np.abs(z['original_concepts']-np.asarray(f['concepts']))))
assert diff<1e-12
out=ROOT/'deleted_fit.pt';assert not out.exists()
torch.save({'ids':ids,'concepts':torch.from_numpy(z['deleted_concepts'].copy())},out)
manifest={'sha256':sha(out),'source_report_sha256':sha(SOURCE/'RESULT.json'),
    'source_packet_sha256':sha(p),'original_concepts_max_diff':diff,
    'intervention':'27 concepts only; saved intercepts and normalization held fixed','contains_targets':False}
(ROOT/'DELETED_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print(json.dumps(manifest))
