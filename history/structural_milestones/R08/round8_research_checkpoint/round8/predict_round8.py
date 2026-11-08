"""Predict without loading any training labels; optionally select an input directory."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from round8_model import Round8Regressor,ROOT,PRE,FEATURES

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--model',type=Path,default=ROOT/'models/round8_model.joblib')
 parser.add_argument('--test-dir',type=Path,default=PRE/'previous/round6_research_checkpoint/round5_research_checkpoint/data/test')
 parser.add_argument('--output',type=Path,default=ROOT/'results/reproduced_round8_predictions.csv')
 args=parser.parse_args()
 test=pd.read_csv(args.test_dir/'test_samples.csv').merge(pd.read_csv(args.test_dir/'test_features.csv'),on='sample_id',validate='one_to_one',sort=False)
 with threadpool_limits(limits=1):
  m=joblib.load(args.model);p=m.predict(test[FEATURES])
 assert p.shape==(len(test),2) and np.isfinite(p).all() and (p>=0).all()
 result=pd.DataFrame({'sample_id':test.sample_id,'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]});args.output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(args.output,index=False,float_format='%.10f',encoding='utf-8')
 print(hashlib.sha256(args.output.read_bytes()).hexdigest())
if __name__=='__main__':main()
