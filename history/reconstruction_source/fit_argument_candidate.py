"""Refit all R17 modules with the preserved cubic recipe and argument-order check."""
import runtime
from runtime import X,Y,CTX,load_base
from rng_state_recovery import training_only
from rebuilt_modules import RebuiltC17,GroupedLattice
from check_curvature_argument_order import ArgumentOrderCurvature
from check_identified_formula import FormulaCubic
from pathlib import Path
import argparse,json,joblib,time,numpy as np

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    training_only();started=time.time();root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
    settings=json.loads((root/'all_module_settings.json').read_text('utf-8'))
    formula=json.loads((root/'formula_absolute_config.json').read_text('utf-8'))
    curve=dict(argument_order='centered',numerator_order='separate',amplitude_position='early')
    model=RebuiltC17();model.base=load_base();model.time=model.base.base.time
    p16=model.base.predict(X);p8=model.base.base.base.r12.base.base.predict(X)
    model.group=GroupedLattice(**settings['group']).fit(X,Y,CTX,model.time)
    model.curvature=ArgumentOrderCurvature(**curve).fit(X,Y,CTX,model.base.base.iron,p8,model.time)
    model.cubic=FormulaCubic(seed=170104,layout='native_response_time_iron',**formula).fit(X,np.log(Y[:,1]/p16[:,1]),model.time,model.base.base.iron)
    model.reconstruction_provenance='Original-label R17 refit with fixed saved R16. Scalar formula configuration and equivalent curvature evaluation order selected by offline historical CSV diagnosis; original missing source not identified.'
    args.output.mkdir();joblib.dump(model,args.output/'model.joblib',compress=3)
    record=dict(seconds=time.time()-started,training_rows=len(Y),saved_R16_used=True,R17_modules_refitted=3,
        seed=170104,formula_settings=formula,curvature_settings=curve,diagnostics=model.cubic.diagnostics,
        hyperparameter_source='Offline method diagnosis against retained CSV, not recovered original source.',
        original_csv_read_during_fit=False,recovered_direction_vectors_used=False)
    (args.output/'training.json').write_text(json.dumps(record,indent=2),'utf-8');print(json.dumps(record,indent=2))
