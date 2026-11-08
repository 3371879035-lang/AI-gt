"""Refit R17 after offline formula diagnosis; never read CSV or recovered directions."""
import runtime
from runtime import X,Y,CTX,load_base
from rng_state_recovery import training_only
from rebuilt_modules import RebuiltC17,GroupedLattice
from layout_curvature import LayoutCurvature
from check_identified_formula import FormulaCubic
from pathlib import Path
import argparse,json,joblib,time,numpy as np

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
    p.add_argument('--formula-config',type=Path);args=p.parse_args()
    training_only();started=time.time()
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
    settings=json.loads((root/'all_module_settings.json').read_text('utf-8'))
    formula=json.loads(args.formula_config.read_text('utf-8')) if args.formula_config else json.loads((root/'remaining_diagnosis/whitening_checks/candidate_03/training.json').read_text('utf-8'))['configuration']
    model=RebuiltC17();model.base=load_base();model.time=model.base.base.time
    p16=model.base.predict(X);p8=model.base.base.base.r12.base.base.predict(X)
    model.group=GroupedLattice(**settings['group']).fit(X,Y,CTX,model.time)
    config=dict(settings['curvature']);config.pop('family')
    model.curvature=LayoutCurvature(**config).fit(X,Y,CTX,model.base.base.iron,p8,model.time)
    model.cubic=FormulaCubic(seed=170104,layout='native_response_time_iron',**formula).fit(X,np.log(Y[:,1]/p16[:,1]),model.time,model.base.base.iron)
    model.reconstruction_provenance='Original-label R17 refit with fixed saved R16. Numerical formula parameters inferred offline using historical records and CSV differences; these constants are reconstruction hypotheses, not independently recovered original source settings.'
    args.output.mkdir(parents=True);joblib.dump(model,args.output/'model.joblib',compress=3)
    record=dict(seconds=time.time()-started,training_rows=len(Y),saved_R16_used=True,R17_modules_refitted=3,
        seed=170104,formula_settings=formula,diagnostics=model.cubic.diagnostics,
        hyperparameter_source='Offline diagnosis using historical CSV differences; not yet confirmed as original setting.',
        original_csv_read_during_fit=False,recovered_direction_vectors_used=False)
    (args.output/'training.json').write_text(json.dumps(record,indent=2),'utf-8');print(json.dumps(record,indent=2),flush=True)
