"""Refit R17 modules from labels with the initialization identified offline."""
import runtime
from runtime import X,Y,CTX,load_base
from rng_state_recovery import training_only
from rebuilt_modules import RebuiltC17,GroupedLattice
from layout_curvature import LayoutCurvature
from replay_rng_state import RNGOffsetCubic
from pathlib import Path
import argparse,json,time,joblib
import numpy as np

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--cubic-config',required=True,type=Path)
    parser.add_argument('--base-model',type=Path);args=parser.parse_args()
    training_only();started=time.time()
    settings=json.loads(args.cubic_config.read_text('utf-8'))
    original=json.loads(Path('D:/AI钢铁/C17_rebuild/history_stationarity_20261102/config_normalized_605.json').read_text('utf-8'))
    model=RebuiltC17();model.base=joblib.load(args.base_model) if args.base_model else load_base();model.time=model.base.base.time
    p16=model.base.predict(X);p8=model.base.base.base.r12.base.base.predict(X)
    model.group=GroupedLattice(**original['group']).fit(X,Y,CTX,model.time)
    config=dict(original['curvature']);config.pop('family')
    model.curvature=LayoutCurvature(**config).fit(X,Y,CTX,model.base.base.iron,p8,model.time)
    model.cubic=RNGOffsetCubic(**settings).fit(X,np.log(Y[:,1]/p16[:,1]),model.time,model.base.base.iron)
    model.reconstruction_provenance='Method and random seed identified offline using historical records and output-derived diagnostic directions; all R17 coefficients and directions independently fitted from original training labels.'
    args.output.mkdir(parents=True);joblib.dump(model,args.output/'model.joblib',compress=3)
    report=dict(training_rows=len(X),saved_R16_used=args.base_model is None,
        base_model=str(args.base_model) if args.base_model else 'original saved R16',R17_modules_refitted=3,
        seconds=time.time()-started,cubic_configuration=settings,cubic=model.cubic.diagnostics,
        group=model.group.diagnostics,curvature=model.curvature.diagnostics,
        reference_csv_read=False,recovered_directions_used_in_training=False)
    (args.output/'training.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(report,indent=2),flush=True)
