"""Independent complete Iron ancestry retraining; no reference in fit."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from runtime import ROOT,load_sources,read_frame

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);args=a.parse_args()
    v20,_,_=load_sources();train=read_frame(args.data,'train');start=time.perf_counter()
    with threadpool_limits(limits=1):model=v20.V20Y().fit(train)
    output=ROOT/'models/cold_v20y.joblib';joblib.dump(model,output,compress=3)
    # Comparison starts only after model fitting and saving have finished.
    test=read_frame(args.data,'test');p=joblib.load(output).predict(test)
    reference=pd.read_csv(args.reference);assert test.sample_id.tolist()==reference.sample_id.tolist()
    delta=abs(p[:,0]-reference.pred_tap_iron.to_numpy(float))
    report={'training_test_data_read':False,'reference_used_for_fitting':False,'complete_v20_ancestry_retrained':True,'rows':len(train),'seconds':time.perf_counter()-start,'iron_max_absolute_difference_tons':float(delta.max()),'iron_mean_absolute_difference_tons':float(delta.mean()),'iron_numerically_equal_within_1e_8':bool((delta<=1e-8).all()),'model_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    (ROOT/'COLD_V20_VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
