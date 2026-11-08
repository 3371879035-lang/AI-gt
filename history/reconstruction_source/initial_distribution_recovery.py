"""Check the actual start distribution and L-BFGS memory using training logs."""
import runtime
from rng_state_recovery import training_only,trace,verify,RECORDED_FIRST
from trace_cubic import TraceCubicPursuit
from joblib import Parallel,delayed
from pathlib import Path
import itertools,json,time
import numpy as np


def screen(seed,legacy_rng,distribution,maxcor):
    training_only()
    constructor=np.random.RandomState if legacy_rng else np.random.default_rng
    rng=constructor(seed)
    starts=rng.normal(size=(3,12)) if distribution=='normal' else rng.uniform(-1,1,size=(3,12))
    rows=[]
    for normalized,slot in itertools.product([False,True],range(3)):
        initial=starts[slot].copy()
        if normalized:initial/=np.linalg.norm(initial)
        trajectory,fit=trace(initial,maxcor,maxiter=17)
        if len(trajectory)<17:continue
        step=trajectory[16]
        rows.append(dict(seed=seed,legacy_rng=legacy_rng,distribution=distribution,maxcor=maxcor,
                         normalized=normalized,offset=12*slot,error17=step['value']-RECORDED_FIRST))
    return rows


if __name__=='__main__':
    # Check the repaired constructor against the requested NumPy draws.
    z=np.zeros((1,12))
    for distribution,layout in itertools.product(['normal','uniform'],['rows','columns','all_columns']):
        model=TraceCubicPursuit(initial_distribution=distribution,start_layout=layout)
        rng=np.random.default_rng(1701);expected_rng=np.random.default_rng(1701)
        shape=(3,12) if layout=='rows' else (12,3) if layout=='columns' else (12,9)
        expected=expected_rng.normal(size=shape) if distribution=='normal' else expected_rng.uniform(-1,1,size=shape)
        if layout=='columns':expected=expected.T
        if layout=='all_columns':
            all_starts=expected.T.reshape(3,3,12)
            actual=model.draw_starts(rng,z,None,1,all_starts)
            expected=all_starts[1]
        else:actual=model.draw_starts(rng,z,None,0,None)
        assert np.array_equal(actual,expected),(distribution,layout)
    print('INITIAL_DISTRIBUTION_CHECK_PASS',flush=True)
    seeds=[0,1,13,17,42,137,617,731,941,1337,1701,1717,1729,1731,2731,5521,
           17017,17317,58237,61717,160031,164917,170031,170101,170131,170617,170731,
           171026,174917,20261031,20261101]
    configs=list(itertools.product(seeds,[False,True],['normal','uniform'],[3,5,7,10,15,20]))
    out=Path('D:/AI钢铁/C17_rebuild/initial_distribution_memory_20261102');out.mkdir()
    from initial_distribution_recovery import screen
    started=time.time();rows=[]
    for index,result in enumerate(Parallel(n_jobs=4,batch_size=8,return_as='generator_unordered',max_nbytes=None)(
            delayed(screen)(*config) for config in configs),1):
        rows.extend(result)
        if index%256==0:print('DISTRIBUTION',index,'/',len(configs),flush=True)
    rows.sort(key=lambda row:abs(row['error17']))
    (out/'first_stage_trials.json').write_text(json.dumps(rows,indent=2),'utf-8')
    exact=Parallel(n_jobs=4,batch_size=4)(delayed(verify)(row) for row in rows[:128])
    exact.sort(key=lambda row:abs(row['exact_error17']))
    report=dict(trials=len(rows),seconds=time.time()-started,exact_candidates=exact,
                selection='Training-label objective at iteration 17; original output CSV excluded')
    (out/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    best={k:v for k,v in exact[0].items() if k!='exact_trajectory'}
    print('COMPLETE',len(rows),report['seconds'],'best',json.dumps(best),flush=True)
