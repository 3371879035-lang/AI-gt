from __future__ import annotations
import argparse,sys,json,hashlib
from pathlib import Path
import joblib,numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;WORK=HERE.parent.parent
V10=WORK/'parallel_rsi_v10_20260923'/'code';V16=WORK/'v16_pressure_cross_target_20260924'/'final_repro';V17=WORK/'v17_bagged_latent_20260925'/'final_repro'
sys.path[:0]=[str(V10),str(V16),str(V17),str(HERE)]
from core import read_test
from deploy import combine_v10
from v16_model import apply
from v18d_model import apply_v18d
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--model-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 b=joblib.load(a.model_dir/'pipeline.joblib');D=read_test(a.data_dir);v=b['v16']
 base=v['anchor'].predict_all(D)['V7A'];traw=v['time'].raw(D,{'V7A':base});z35=v['i35'].main.predict(D[v['i35'].cols].to_numpy(float));z50=v['i50'].main.predict(D[v['i50'].cols].to_numpy(float));v10=combine_v10(base,traw,z35,z50)
 v16=apply(v10,D,v['extra']);p=apply_v18d(v16,D,b['extra18'])
 out=pd.DataFrame({'sample_id':D.sample_id.astype(str),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]});vals=out.iloc[:,1:].to_numpy(float)
 if len(out)!=322 or not out.sample_id.is_unique or not np.isfinite(vals).all() or (vals<=0).any():raise ValueError('bad output')
 out.to_csv(a.output,index=False,float_format='%.10f');print(json.dumps({'rows':len(out),'sha256':sha(a.output)}))
if __name__=='__main__':main()
