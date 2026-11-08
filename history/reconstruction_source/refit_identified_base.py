"""Cold-refit the surviving R16 implementation for the recovered R17 run."""
import runtime
from runtime import X,Y,XT,CTX,refit_base,load_base
from rng_state_recovery import training_only
from pathlib import Path
import numpy as np
import json,joblib,time,warnings

if __name__=='__main__':
    training_only();started=time.time()
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/cold_r16');out.mkdir()
    with warnings.catch_warnings(record=True) as messages:
        model=refit_base({})
    joblib.dump(model,out/'model16.joblib',compress=3)
    saved=load_base();differences={}
    for name,x in [('training',X),('prediction',XT)]:
        delta=model.predict(x)-saved.predict(x)
        differences[name]=dict(mean_absolute=np.abs(delta).mean(0).tolist(),maximum_absolute=np.abs(delta).max(0).tolist())
    report=dict(seconds=time.time()-started,rows=len(Y),differences_vs_saved_R16=differences,
        warnings=[str(w.message) for w in messages],reference_csv_read=False)
    (out/'training.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report,indent=2),flush=True)
