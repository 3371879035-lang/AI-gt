"""Recompute existing training-only first-stage endpoints; no teacher input."""
import runtime
from rng_state_recovery import training_only,trace
from pathlib import Path
from joblib import Parallel,delayed
import json,time
import numpy as np
import pandas as pd

ROOT=Path('D:/AI钢铁/C17_rebuild')
SEARCHES=['rng_state_trajectory_20261102','rng_iteration17_seeds_0_65536_20261102',
          'legacy_iteration17_seeds_0_8192_20261102','rng_iteration17_seeds_160000_180000_20261102',
          'initial_distribution_memory_20261102']


def replay_block(records):
    training_only();output=[]
    for record in records:
        constructor=np.random.RandomState if record['legacy_rng'] else np.random.default_rng
        rng=constructor(record['seed']);size=record['offset']+12
        values=rng.normal(size=size) if record['distribution']=='normal' else rng.uniform(-1,1,size=size)
        initial=values[record['offset']:].copy()
        if record['normalized']:initial/=np.linalg.norm(initial)
        trajectory,fit=trace(initial,record['maxcor'],maxiter=17)
        output.append((record,fit.x,float(fit.fun),int(fit.nit)))
    return output


if __name__=='__main__':
    training_only();records={}
    for search in SEARCHES:
        directory=ROOT/search
        if (directory/'first_stage_trajectories.csv').exists():
            frame=pd.read_csv(directory/'first_stage_trajectories.csv')
        else:frame=pd.DataFrame(json.loads((directory/'first_stage_trials.json').read_text('utf-8')))
        frame=frame.loc[frame.error17.abs()<1e-8]
        for row in frame.to_dict('records'):
            record=dict(seed=int(row['seed']),offset=int(row['offset']),normalized=bool(row['normalized']),
                        maxcor=int(row['maxcor']),legacy_rng=bool(row.get('legacy_rng',False)),
                        distribution=row.get('distribution','normal'))
            records[json.dumps(record,sort_keys=True)]=record
    rows=list(records.values());out=ROOT/'endpoint_method_diagnosis_20261102';out.mkdir()
    (out/'training_configurations.json').write_text(json.dumps(rows,indent=2),'utf-8')
    print('TRAINING_ENDPOINTS',len(rows),flush=True)
    from replay_stored_endpoints import replay_block
    started=time.time();completed=[];vectors=[];values=[];iterations=[]
    for block in Parallel(n_jobs=4,batch_size=1,return_as='generator_unordered',max_nbytes=None)(
            delayed(replay_block)(rows[i:i+64]) for i in range(0,len(rows),64)):
        for row,vector,value,nit in block:
            completed.append(row);vectors.append(vector);values.append(value);iterations.append(nit)
        if len(completed)%4096==0:print('ENDPOINTS',len(completed),'/',len(rows),flush=True)
    (out/'endpoint_configurations.json').write_text(json.dumps(completed,indent=2),'utf-8')
    np.savez(out/'label_trained_endpoints.npz',vectors=vectors,objectives=values,iterations=iterations)
    report=dict(count=len(rows),seconds=time.time()-started,original_training_labels_only=True,
                teacher_outputs_read=False,teacher_directions_read=False,
                selection='Existing training objective within 1e-8 of recorded first-stage value')
    (out/'training_completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print('COMPLETE',json.dumps(report),flush=True)
