import runtime
from runtime import ROOT,X,Y,XT,CTX,D,TEST,load_base,refit_base
from rebuilt_modules import RebuiltC17
from pathlib import Path
import argparse,json,hashlib,time,joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

TARGET=ROOT/'reference_c17.csv'
TARGET_HASH='20538b13283b029b2cb4d0a8733de88e9a8aff7c89cbb3ae27197f9baca73164'

def save(p,path):
    pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(path,index=False,float_format='%.10f',lineterminator='\n')

def compare(p,out):
    assert hashlib.sha256(TARGET.read_bytes()).hexdigest()==TARGET_HASH
    target=pd.read_csv(TARGET);assert target.sample_id.tolist()==TEST.sample_id.tolist()
    a=target.iloc[:,1:].to_numpy();d=p-a
    record=dict(reference_csv=str(TARGET),reference_sha256=TARGET_HASH,rows=len(a),max_abs_difference=np.abs(d).max(0).tolist(),mean_abs_difference=np.abs(d).mean(0).tolist(),rms_difference=np.sqrt(np.mean(d*d,axis=0)).tolist(),identical_numeric_rows=int(np.all(p==a,axis=1).sum()),rows_within_1e_6=int(np.all(np.abs(d)<=1e-6,axis=1).sum()),csv_bytes_identical=(out/'result.csv').read_bytes()==TARGET.read_bytes(),note='Prediction differences from the retained C17 output, not hidden-label WMAPE or an official score.')
    table=pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),C17_iron=a[:,0],rebuilt_iron=p[:,0],iron_difference=d[:,0],C17_time=a[:,1],rebuilt_time=p[:,1],time_difference=d[:,1]))
    table.to_csv(out/'comparison.csv',index=False,lineterminator='\n')
    return record

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['train','predict','compare']);parser.add_argument('--output',type=Path,default=ROOT/'model');parser.add_argument('--config',type=Path,default=ROOT/'round17_rebuild_config.json');parser.add_argument('--refit-base',action='store_true');args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    if args.command=='compare':
        frame=pd.read_csv(out/'result.csv');assert frame.sample_id.tolist()==TEST.sample_id.tolist()
        record=compare(frame.iloc[:,1:].to_numpy(),out);(out/'comparison_summary.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(record,ensure_ascii=False,indent=2));return
    with threadpool_limits(1):
        if args.command=='train':
            config=json.loads(args.config.read_text(encoding='utf-8'));base=refit_base(config) if args.refit_base else load_base()
            model=RebuiltC17().fit(X,Y,CTX,base,config);p=model.predict(XT)
            joblib.dump(model,out/'model.joblib',compress=3);save(p,out/'result.csv')
            reloaded=joblib.load(out/'model.joblib').predict(XT);save(reloaded,out/'reloaded.csv')
            g,h,q=model.components(XT);np.savez_compressed(out/'components.npz',g=g,h=h,q=q)
            record=dict(config=config,base_refitted=args.refit_base,new_module_fits=3,training_rows=len(Y),group_diagnostics=model.group.diagnostics,curvature_diagnostics=model.curvature.diagnostics,cubic_diagnostics=model.cubic.diagnostics,reload_identical=(out/'result.csv').read_bytes()==(out/'reloaded.csv').read_bytes())
        else:
            model=joblib.load(out/'model.joblib');p=model.predict(XT);save(p,out/'reloaded.csv')
            record=dict(reload_identical=(out/'result.csv').read_bytes()==(out/'reloaded.csv').read_bytes())
    record['seconds']=time.time()-start
    record['rebuilt_official_score']=None
    (out/('training.json' if args.command=='train' else 'reload_check.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
