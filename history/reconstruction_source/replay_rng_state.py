"""Replay three-start finite training after locating a random-stream fingerprint."""
import runtime
from runtime import X,Y,load_base
from whitened_cubic import WhitenedCubicPursuit
from rng_state_recovery import training_only
from pathlib import Path
from joblib import Parallel,delayed
import argparse,json,time,joblib
import numpy as np

LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])


class RNGOffsetCubic(WhitenedCubicPursuit):
    def __init__(self,normal_offset=0,stream_schedule='continuous',**kwargs):
        super().__init__(**kwargs)
        self.normal_offset=normal_offset
        self.stream_schedule=stream_schedule

    def draw_starts(self,rng,z,residual,stage,all_starts):
        if stage==0 or self.stream_schedule!='continuous':
            seed=self.seed
            if self.stream_schedule=='stage':seed+=stage
            elif self.stream_schedule=='stage100':seed+=100*stage
            elif self.stream_schedule=='sequence':seed=[seed,stage]
            constructor=np.random.RandomState if self.legacy_rng else np.random.default_rng
            self.stream_rng=constructor(seed)
            if self.initial_distribution=='normal':self.stream_rng.normal(size=self.normal_offset)
            else:self.stream_rng.uniform(-1,1,size=self.normal_offset)
        if self.initial_distribution=='normal':return self.stream_rng.normal(size=(3,z.shape[1]))
        return self.stream_rng.uniform(-1,1,size=(3,z.shape[1]))


_context=None


def fit_one(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    first=RNGOffsetCubic(**config).fit(X,target,base.base.time,base.base.iron,stages=1)
    d=first.diagnostics[0]
    row=dict(configuration=config,first=d,first_error=d['training_direction_objective']-LOSSES[0])
    if d['iterations']!=17 or abs(row['first_error'])>2e-10:return row,None
    model=RNGOffsetCubic(**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([v['training_direction_objective'] for v in model.diagnostics])-LOSSES
    row.update(diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(np.abs(errors).max()),
               iteration_match=[v['iterations'] for v in model.diagnostics]==[17,25,23],
               status_match=[v['success'] for v in model.diagnostics]==[True,False,True])
    return row,model


def stop_index(trajectory,ftol,gtol):
    return next((i+1 for i,v in enumerate(trajectory) if v['decrease']<=ftol or v['gradient_max']<=gtol),25)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--search',type=Path,required=True)
    parser.add_argument('--first-candidates',type=int)
    parser.add_argument('--stage-schedules',action='store_true')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--retain-all',action='store_true')
    args=parser.parse_args();out=args.search/'complete_replay';out.mkdir()
    records=json.loads((args.search/'completed.json').read_text('utf-8'))['exact_candidates']
    if args.first_candidates is not None:records=records[:args.first_candidates]
    configs={}
    for row in records:
        history=row['exact_trajectory'];at=history[16]
        fthreshold=min(v['decrease'] for v in history[:16]);gthreshold=min(v['gradient_max'] for v in history[:16])
        ftols=[0.,1e-12,1e-11,1e-10,1e-9,np.finfo(float).eps*1e7,1e-8]
        gtols=[0.,1e-8,1e-7,1e-6,1e-5]
        if 0<at['decrease']<fthreshold:ftols.append(float(np.sqrt(at['decrease']*fthreshold)))
        if 0<at['gradient_max']<gthreshold:gtols.append(float(np.sqrt(at['gradient_max']*gthreshold)))
        for ftol in ftols:
            for gtol in gtols:
                if stop_index(history,ftol,gtol)!=17:continue
                for slot in range(3):
                    offset=row['offset']-12*slot
                    if offset<0:continue
                    schedules=[('continuous',False),('continuous',True)]
                    if args.stage_schedules:schedules += [(name,False) for name in ['stage','stage100','sequence']]
                    for schedule,reuse in schedules:
                        config=dict(seed=row['seed'],layout='native_response_time_iron',normal_offset=offset,
                                    normalize_starts=row['normalized'],reuse_starts=reuse,optimizer_memory=row['maxcor'],
                                    projection_alpha=.01,direction_alpha=1000.,maxiter=25,ftol=ftol,gtol=gtol,
                                    stream_schedule=schedule,legacy_rng=row.get('legacy_rng',False),
                                    initial_distribution=row.get('distribution','normal'))
                        configs[json.dumps(config,sort_keys=True)]=config
    from replay_rng_state import fit_one
    started=time.time();rows=[];retained=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=args.jobs,batch_size=8,return_as='generator_unordered',max_nbytes=None)(
            delayed(fit_one)(config) for config in configs.values()),1):
        rows.append(row)
        if model is not None:
            retained.append((row,model))
            if not args.retain_all:
                retained.sort(key=lambda pair:pair[0]['max_log_error']);retained=retained[:24]
        if index%256==0:print('REPLAY',index,'/',len(configs),'retained',len(retained),flush=True)
    (out/'training_trials.json').write_text(json.dumps(rows,indent=2),'utf-8')
    saved=[]
    for index,(row,model) in enumerate(retained):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(directory)))
    report=dict(total=len(rows),seconds=time.time()-started,retained=saved,
                selection='Historical training objectives and stopping steps; no original prediction CSV input')
    (out/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print('DONE',len(rows),'seconds',report['seconds'],'best',json.dumps(saved[0] if saved else None),flush=True)
