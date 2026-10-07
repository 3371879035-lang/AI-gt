from __future__ import annotations
import argparse,sys,json,hashlib
from pathlib import Path
import joblib,numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
V10=HERE.parent.parent/'parallel_rsi_v10_20260923'/'code'
sys.path.insert(0,str(V10));sys.path.insert(0,str(HERE))
from core import read_test
from deploy import combine_v10
from v16_model import apply

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--model-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 b=joblib.load(a.model_dir/'pipeline.joblib');D=read_test(a.data_dir);base=b['anchor'].predict_all(D)['V7A'];traw=b['time'].raw(D,{'V7A':base});z35=b['i35'].main.predict(D[b['i35'].cols].to_numpy(float));z50=b['i50'].main.predict(D[b['i50'].cols].to_numpy(float));v10=combine_v10(base,traw,z35,z50);p=apply(v10,D,b['extra'])
 out=pd.DataFrame({'sample_id':D.sample_id.astype(str),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]});out.to_csv(a.output,index=False,float_format='%.10f');print(json.dumps({'rows':len(out),'sha256':sha(a.output)}))
if __name__=='__main__':main()
