"""Recover optimizer traces from original labels and historical training scalars."""
import runtime
from fast_trace_screen import geometry
from pathlib import Path
from scipy.optimize import minimize
from joblib import Parallel,delayed
import argparse,csv,json,sys,time
import numpy as np

RECORDED_FIRST=-.00687112949424888
_streams={}
_guarded=False


def training_only():
    global _guarded
    if _guarded:return
    def guard(event,args):
        if event=='open' and isinstance(args[0],str) and Path(args[0]).name in {
            'reference_c17.csv','round17_research_predictions.csv',
            'recovered_directions.npz','c17_cubic_tensor_recovery.npz'}:
            raise RuntimeError('Forbidden training input: '+args[0])
    sys.addaudithook(guard);_guarded=True


def objective_factory(exact=False):
    z,lower,inverse,r,rp,energy=geometry('native_response_time_iron')
    def objective(v):
        norm=np.linalg.norm(v);u=v/norm;t=z@u
        g=t**3 if exact else t*t*t
        g-=lower@(inverse@g)
        num,den=r@g,g@g
        if exact:
            jac=3*t[:,None]**2*z;jac-=lower@(inverse@jac)
            grad=-2*num/den/energy*(jac.T@r-num/den*(jac.T@g))
        else:
            hg=g-lower@(inverse@g)
            grad=-2*num/den/energy*(z.T@(3*t*t*(rp-num/den*hg)))
        return -num*num/(den*energy),(grad-u*(u@grad))/norm
    return objective


def trace(initial,maxcor=10,exact=False,maxiter=25):
    objective=objective_factory(exact)
    trajectory=[]
    previous=objective(initial)[0]
    def callback(v):
        nonlocal previous
        value,gradient=objective(v)
        trajectory.append(dict(value=float(value),gradient_max=float(np.abs(gradient).max()),
                               decrease=float((previous-value)/max(1.,abs(previous),abs(value)))))
        previous=value
    fit=minimize(objective,initial,jac=True,method='L-BFGS-B',callback=callback,
                 options=dict(maxiter=maxiter,ftol=0.,gtol=0.,maxcor=maxcor))
    return trajectory,fit


def block(seed,normalized,begin,end,limit,maxcor):
    training_only()
    if seed not in _streams:
        _streams[seed]=np.random.default_rng(seed).normal(size=limit+36)
    stream=_streams[seed];rows=[]
    for offset in range(begin,end):
        initial=stream[offset:offset+12].copy()
        if normalized:initial/=np.linalg.norm(initial)
        trajectory,fit=trace(initial,maxcor)
        if len(trajectory)<17:
            rows.append(dict(seed=seed,offset=offset,normalized=normalized,maxcor=maxcor,
                             iterations=len(trajectory),error17=None,termination=str(fit.message)))
            continue
        step=trajectory[16]
        rows.append(dict(seed=seed,offset=offset,normalized=normalized,maxcor=maxcor,
                         iterations=len(trajectory),error17=step['value']-RECORDED_FIRST,
                         value17=step['value'],gradient_max17=step['gradient_max'],decrease17=step['decrease'],
                         smallest_previous_decrease=min(v['decrease'] for v in trajectory[:16]),
                         smallest_previous_gradient=min(v['gradient_max'] for v in trajectory[:16])))
    return rows


def verify(row):
    training_only()
    constructor=np.random.RandomState if row.get('legacy_rng',False) else np.random.default_rng
    rng=constructor(row['seed']);size=row['offset']+12
    values=rng.normal(size=size) if row.get('distribution','normal')=='normal' else rng.uniform(-1,1,size=size)
    initial=values[row['offset']:].copy()
    if row['normalized']:initial/=np.linalg.norm(initial)
    trajectory,fit=trace(initial,row['maxcor'],True)
    step=trajectory[16]
    return dict(row,exact_error17=step['value']-RECORDED_FIRST,exact_trajectory=trajectory,
                exact_iterations=len(trajectory),exact_message=str(fit.message))


def seed_block(begin,end,maxcor,legacy_rng=False):
    training_only();rows=[]
    for seed in range(begin,end):
        constructor=np.random.RandomState if legacy_rng else np.random.default_rng
        starts=constructor(seed).normal(size=(3,12))
        for normalized in [False,True]:
            for slot,initial in enumerate(starts):
                v=initial/np.linalg.norm(initial) if normalized else initial.copy()
                trajectory,fit=trace(v,maxcor,maxiter=17)
                row=dict(seed=seed,offset=slot*12,normalized=normalized,maxcor=maxcor,legacy_rng=legacy_rng,
                         iterations=len(trajectory),error17=None)
                if len(trajectory)>=17:
                    step=trajectory[16]
                    row.update(error17=step['value']-RECORDED_FIRST,value17=step['value'],
                               gradient_max17=step['gradient_max'],decrease17=step['decrease'],
                               smallest_previous_decrease=min(v['decrease'] for v in trajectory[:16]),
                               smallest_previous_gradient=min(v['gradient_max'] for v in trajectory[:16]))
                rows.append(row)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=1024)
    parser.add_argument('--maxcor',type=int,default=10)
    parser.add_argument('--seed-start',type=int,default=0)
    parser.add_argument('--seed-stop',type=int)
    parser.add_argument('--legacy-rng',action='store_true')
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    seeds=[0,1,13,17,42,137,731,1337,1701,1717,1731,5521,17017,61717,
           160031,164917,170031,171026,174917,170731,20261031,20261101]
    tasks=[(seed,norm,start,min(start+64,args.limit),args.limit,args.maxcor)
           for seed in seeds for norm in [False,True] for start in range(0,args.limit,64)]
    from rng_state_recovery import block,verify,seed_block
    worker=block;total=len(seeds)*2*args.limit
    if args.seed_stop is not None:
        tasks=[(start,min(start+64,args.seed_stop),args.maxcor,args.legacy_rng) for start in range(args.seed_start,args.seed_stop,64)]
        worker=seed_block;total=(args.seed_stop-args.seed_start)*6
    started=time.time();rows=[];best=None
    for result in Parallel(n_jobs=args.jobs,batch_size=1,return_as='generator_unordered',max_nbytes=None)(delayed(worker)(*task) for task in tasks):
        rows.extend(result)
        valid=[row for row in result if row['error17'] is not None]
        if valid:
            candidate=min(valid,key=lambda row:abs(row['error17']))
            if best is None or abs(candidate['error17'])<abs(best['error17']):
                best=candidate;print('BEST',len(rows),json.dumps(best),flush=True)
        if len(rows)%4096==0:print('PROGRESS',len(rows),'/',total,'seconds',round(time.time()-started,1),flush=True)
    fields=sorted(set().union(*(row.keys() for row in rows)))
    with (args.output/'first_stage_trajectories.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    valid=sorted([row for row in rows if row['error17'] is not None],key=lambda row:abs(row['error17']))
    chosen=valid[:256 if args.seed_stop is not None else 80]
    exact=Parallel(n_jobs=args.jobs,batch_size=2)(delayed(verify)(row) for row in chosen)
    exact.sort(key=lambda row:abs(row['exact_error17']))
    report=dict(trials=len(rows),seconds=time.time()-started,optimizer_memory=args.maxcor,
                random_normal_offsets=[0,args.limit-1],selection='Training-label objective at historical iteration 17',
                reference_csv_read=False,exact_candidates=exact)
    if args.seed_stop is not None:
        report.update(seed_range=[args.seed_start,args.seed_stop-1],random_normal_offsets=[0,12,24])
    (args.output/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print('DONE',len(rows),'seconds',report['seconds'],'best_exact',json.dumps(exact[0]),flush=True)
