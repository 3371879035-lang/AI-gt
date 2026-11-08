"""Train the identified cubic module on labels under a selected runtime."""
import runtime
from runtime import X,Y,XT,load_base
from rng_state_recovery import training_only
from replay_rng_state import RNGOffsetCubic
from pathlib import Path
from threadpoolctl import threadpool_info
import argparse,numpy as np,json,joblib,time,platform,scipy

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();training_only();started=time.time()
    root=Path(__file__).resolve().parent.parent/'C17_rebuild/identified_seed170104_20261102'
    settings=json.loads((root/'cubic_config.json').read_text('utf-8'))
    base=load_base();p16=base.predict(X);p16t=base.predict(XT)
    model=RNGOffsetCubic(**settings).fit(X,np.log(Y[:,1]/p16[:,1]),base.base.time,base.base.iron)
    args.output.mkdir(parents=True)
    joblib.dump(model,args.output/'cubic.joblib',compress=3)
    np.savez(args.output/'computed.npz',base_training=p16,base_prediction=p16t,
             q_training=model.predict(X),q_prediction=model.predict(XT),
             coordinates=model.coordinates(X))
    recorded=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-recorded
    row=dict(configuration=settings,diagnostics=model.diagnostics,log_errors=errors.tolist(),
             max_log_error=float(abs(errors).max()),seconds=time.time()-started,
             platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,libraries=threadpool_info(),
             reference_csv_read=False,recovered_direction_vectors_used=False)
    (args.output/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
    print(json.dumps({k:v for k,v in row.items() if k!='libraries'},indent=2),flush=True)
