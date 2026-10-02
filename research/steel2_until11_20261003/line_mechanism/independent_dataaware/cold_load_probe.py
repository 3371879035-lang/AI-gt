"""Fresh-process serving verification: no target arrays read."""
import argparse,hashlib,json,pathlib
import numpy as np
import dataaware_median_mlp as m
parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
job=json.loads(pathlib.Path(args.job).read_text('utf-8'));root=pathlib.Path(job['root']);modelpath=root/'artifacts'/job['job_id']/'model.pt'
model=m.IndependentModel.load(modelpath)
with np.load(root/'data/dataset.npz') as z:x=z['X']
with np.load(root/'artifacts'/job['job_id']/'predictions.npz') as z:idx=z['valid_idx'];reference=z['pred']
pred=model.predict(x[idx]);assert np.array_equal(pred,reference)
# Parent values are outside this graph; ignoring them is an intentional contract.
assert np.array_equal(model.predict(x[idx],np.full((len(idx),2),-12345.)),reference)
report=dict(status='PASS',independent_process=True,exact_bitwise_query_rows=len(idx),targets_accessed=False,
 model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256((modelpath.parent/'predictions.npz').read_bytes()).hexdigest(),
 source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [pathlib.Path(m.__file__),pathlib.Path(__file__)]},
 parent_input_invariance=True,actual_model_diagnostics=model.diagnostics())
(modelpath.parent/'INDEPENDENT_COLD_LOAD.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(dict(status='PASS',job_id=job['job_id'],query_rows=len(idx)),ensure_ascii=False))
