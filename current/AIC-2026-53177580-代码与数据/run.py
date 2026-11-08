"""Single submission entry point: prediction, fixed-R16 training and CSV comparison."""
from pathlib import Path
import sys,os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
TEAM='AIC-2026-53177580'
sys.path.insert(0,str(ROOT/'src'))
import argparse,json,csv,time
from decimal import Decimal,ROUND_HALF_UP


def save_prediction(model,x,ids,path):
    import numpy as np,pandas as pd
    prediction=model.predict(x)
    if prediction.shape!=(len(x),2) or not np.isfinite(prediction).all() or (prediction<=0).any():
        raise ValueError('Model output must contain two finite positive targets per row.')
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(sample_id=ids,pred_tap_iron=prediction[:,0],pred_tap_time_len=prediction[:,1])).to_csv(
        path,index=False,float_format='%.10f',lineterminator='\n')


def predict(args):
    import runtime,joblib,pandas as pd
    if args.input:
        frame=pd.read_csv(args.input,float_precision='round_trip')
        if not frame.sample_id.is_unique:raise ValueError('sample_id must be unique.')
        x=frame[runtime.X.columns];ids=frame.sample_id.to_numpy()
    else:x,ids=runtime.XT,runtime.TEST.sample_id.to_numpy()
    save_prediction(joblib.load(args.model),x,ids,args.output)
    print(f'Prediction saved: {args.output} ({len(x)} rows)')


def train(args):
    import runtime,joblib,numpy as np
    from rebuilt_modules import RebuiltC17,GroupedLattice
    from rescue_iron_mixed import MixedKernelCurvature
    from check_identified_formula import FormulaCubic
    config=json.loads((ROOT/'config.json').read_text('utf-8'))
    started=time.perf_counter();x,y=runtime.X,runtime.Y
    # The historical C17 result CSV is not read by this training path.
    model=RebuiltC17();model.base=runtime.load_base();model.time=model.base.base.time
    p16=model.base.predict(x);p8=model.base.base.base.r12.base.base.predict(x)
    model.group=GroupedLattice(**config['group']).fit(x,y,runtime.CTX,model.time)
    model.curvature=MixedKernelCurvature(**config['curvature']['parameters']).fit(
        x,y,runtime.CTX,model.base.base.iron,p8,model.time)
    model.cubic=FormulaCubic(seed=170104,layout='native_response_time_iron',**config['cubic']).fit(
        x,np.log(y[:,1]/p16[:,1]),model.time,model.base.base.iron)
    model.reconstruction_provenance='Reconstructed R17 trained on original labels with fixed saved R16. Numerical conventions selected by offline historical-record and output comparison.'
    args.output_dir.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,args.output_dir/'retrained_model.joblib',compress=3)
    save_prediction(model,runtime.XT,runtime.TEST.sample_id.to_numpy(),args.output_dir/'retrained_result.csv')
    record=dict(training_rows=len(x),prediction_rows=len(runtime.XT),fixed_saved_R16=True,
        R17_modules_retrained=3,original_C17_csv_read=False,recovered_directions_used=False,
        seconds=time.perf_counter()-started,cubic_diagnostics=model.cubic.diagnostics)
    (args.output_dir/'training_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps(record,ensure_ascii=False,indent=2))


def compare(args):
    def read(path):
        with path.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.reader(f))
        if rows[0]!=['sample_id','pred_tap_iron','pred_tap_time_len']:raise ValueError('Unexpected CSV columns.')
        return rows[1:]
    actual,reference=read(args.input),read(args.reference)
    if [row[0] for row in actual]!=[row[0] for row in reference]:raise ValueError('Sample IDs or order differ.')
    n=len(reference);errors=[[abs(Decimal(a[j])-Decimal(b[j])) for a,b in zip(actual,reference)] for j in (1,2)]
    report=dict(rows=n,exact_10_decimal=[sum(v==0 for v in e) for e in errors],
        both_columns_exact=sum(a==b==0 for a,b in zip(*errors)),
        mean_absolute_difference_csv_units=[str(sum(e)/n) for e in errors],
        maximum_absolute_difference_csv_units=[str(max(e)) for e in errors],
        time_unit='minutes',identical_bytes=args.input.read_bytes()==args.reference.read_bytes())
    quant=Decimal('.000001')
    report['exact_after_rounding_6_decimals']=[sum(Decimal(a[j]).quantize(quant,rounding=ROUND_HALF_UP)==Decimal(b[j]).quantize(quant,rounding=ROUND_HALF_UP) for a,b in zip(actual,reference)) for j in (1,2)]
    # Triangle-inequality bound; this does not compute a new official test score.
    reference_totals=[sum(Decimal(row[j]) for row in reference) for j in (1,2)]
    receipt_wmape_upper=[Decimal('.034040'),Decimal('.034830')]
    report['score_change_upper_bound_from_receipt']=str(Decimal(50)*sum(sum(e)*(1+w)/total for e,w,total in zip(errors,receipt_wmape_upper,reference_totals)))
    report['score_bound_assumption']='Original WMAPE is at most displayed receipt WMAPE + 0.000001 per target; no hidden test labels or new platform score.'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('predict',help='Load the submitted model and predict the 548 test rows or a merged input table.')
    p.add_argument('--model',type=Path,default=ROOT.parent/(TEAM+'-模型文件')/'model.joblib')
    p.add_argument('--input',type=Path,help='Optional merged CSV with sample_id and the 22 feature columns.')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/result.csv');p.set_defaults(action=predict)
    p=sub.add_parser('train',help='Retrain the three R17 modules from original labels, retaining the saved R16 base.')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs');p.set_defaults(action=train)
    p=sub.add_parser('compare',help='Compare completed predictions with the historical highest-score CSV.')
    p.add_argument('--input',type=Path,default=ROOT/'outputs/result.csv')
    p.add_argument('--reference',type=Path,default=ROOT.parent/(TEAM+'-赛题结果文档')/'result.csv')
    p.add_argument('--output',type=Path);p.set_defaults(action=compare)
    args=parser.parse_args();args.action(args)
