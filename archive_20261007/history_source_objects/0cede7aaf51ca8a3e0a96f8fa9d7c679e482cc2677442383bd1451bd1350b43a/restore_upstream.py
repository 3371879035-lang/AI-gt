"""Rebuild MDV2 from its pinned training recipe and serialize real parameters."""
from pathlib import Path
import argparse,json,time,shutil,hashlib
import numpy as np,torch,joblib
from threadpoolctl import threadpool_limits
from runtime import ROOT,FEATURES,load_sources,read_frame

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--v20-model',type=Path);a.add_argument('--cold-v20',action='store_true');a.add_argument('--model-dir',type=Path,default=ROOT/'models');args=a.parse_args()
    v20,learners,_=load_sources();train=read_frame(args.data,'train');x=train[FEATURES].to_numpy(float);y=train[['tap_iron','tap_time_len']].to_numpy(float)
    output=args.model_dir;output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    if args.cold_v20:
        with threadpool_limits(limits=1):model=v20.V20Y().fit(train)
        joblib.dump(model,output/'v20y.joblib',compress=3)
    elif args.v20_model:
        shutil.copy2(args.v20_model,output/'v20y.joblib')
    else:raise ValueError('Specify trusted source model or cold training')
    print(json.dumps({'v20_saved':True,'cold_v20':args.cold_v20,'seconds':time.perf_counter()-started}),flush=True)
    rec=json.loads((ROOT/'source/mdv2_recipe.json').read_text('utf-8'))
    # This training call never opens test files; evaluation is a training feature
    # probe only, used to check serialization before the separate test comparison.
    started=time.perf_counter();probe=x[:4].copy()
    raw,meta=learners.fit_predict(rec['recipe'],x,y,probe,seed=rec['seed'],feature_names=FEATURES)
    rep,tf=learners._EXPORT_PREPROCESSING;joint,tm=learners._EXPORT_TEACHER_MODELS
    joblib.dump((rep,tf,joint,tm),output/'mdv2_preprocessing_teacher.joblib',compress=3)
    torch.save(learners._EXPORT_NEURAL,output/'mdv2_net.pt')
    (output/'mdv2_bounds.json').write_text(json.dumps({'lower':(y.min(0)*.2).tolist(),'upper':(y.max(0)*5).tolist()},indent=2)+'\n',encoding='utf-8')
    meta.update(serialized_real_model=True,test_data_read=False,reference_prediction_read=False,restoration_runtime_seconds=time.perf_counter()-started)
    (output/'mdv2_training.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    np.save(output/'mdv2_training_probe.npy',raw)
    print(json.dumps({'mdv2_saved':True,'epochs':meta['actual_epochs'],'seconds':meta['restoration_runtime_seconds'],'model_parameters':meta['trainable_parameters']}),flush=True)

if __name__=='__main__':main()
