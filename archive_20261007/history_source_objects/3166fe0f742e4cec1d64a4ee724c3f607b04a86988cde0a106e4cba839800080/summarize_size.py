"""Recompute paired size results and archive immutable receipts."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_checked_size',HERE/'size_check.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def main():
    p=m.read(m.RUN/'PROTOCOL.json');m.verify(p['source_and_input_sha256'])
    sys.path.insert(0,str(m.WORK/'v20y_final_20260926'));import core
    data=core.read_train(m.old.DATA);rows=[];previous_valid=None
    for size in ('small','full'):
        folder=m.RUN/'jobs'/f'r19b_size_{size}';result=m.read(folder/'result.json')
        if result['status']!='completed' or m.sha(folder/'prediction.npz')!=result['prediction_sha256']:
            raise ValueError('Missing or invalid completed evidence')
        a=np.load(folder/'prediction.npz');tr,va=m.old.rows_for_size(p['fold'],size)
        if a['train'].tolist()!=tr or a['valid'].tolist()!=va:raise ValueError('Rows changed')
        if previous_valid is not None and previous_valid!=va:raise ValueError('Validation must match across sizes')
        previous_valid=va
        with np.load(m.REPO/p['caches'][size]) as old:base=m.reference(old,p['fold'],size)
        np.testing.assert_array_equal(base,a['baseline'])
        np.testing.assert_array_equal(base[:,1],a['prediction'][:,1])
        np.testing.assert_array_equal(a['raw'][:,0],a['prediction'][:,0])
        alpha=result['learner']['alpha']
        np.testing.assert_array_equal((1-alpha)*a['baseline_predictions'][:,0]+alpha*a['candidate_predictions'][:,0],a['raw'][:,0])
        # Match the worker's row-major advanced indexing so floating-point sums
        # follow the same order, rather than loosening equality for a few ULPs.
        y=data[m.old.TARGETS].to_numpy(float)[va]
        b=m.old.metric(y,base);c=m.old.metric(y,a['prediction'])
        if b!=result['baseline'] or c!=result['candidate']:raise ValueError('Metric differs')
        rows.append(dict(size=size,train_rows=len(tr),valid_rows=len(va),alpha=alpha,baseline=b,candidate=c,
                         delta=c['score']-b['score'],fresh_baseline_max_difference=result['baseline_replay_max_difference']))
        target=HERE/'evidence/r19b_size/jobs'/folder.name;target.mkdir(parents=True,exist_ok=True)
        for name in ('result.json','prediction.npz'):shutil.copyfile(folder/name,target/name)
        np.savez_compressed(target/'MATCHED.npz',train=a['train'],valid=a['valid'],truth=y,baseline=base,prediction=a['prediction'])
    for name in ('PROTOCOL.json','BATCH.json','EXECUTION.json'):
        shutil.copyfile(m.RUN/name,HERE/'evidence/r19b_size'/name)
    samples=[]
    for path in (m.RUN/'scheduler/resource_samples').glob('*.json'):samples.extend(m.read(path))
    result=dict(rows=rows,same_validation_rows=True,all_components_refit=False,
                resources=dict(peak_active=max(len(s['active']) for s in samples),min_available_gib=min(s['resources']['available_gib'] for s in samples)),
                decision='Retain candidate for further confirmation' if rows[-1]['delta']>0 else 'Stop this calibration branch; no submission prepared',
                limitations='Same 689 historically reused validation rows. Fresh Iron pipeline, reused unchanged matched Time reference. Neither a new holdout nor official performance.')
    m.write(HERE/'R19B_SIZE_RESULTS.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
