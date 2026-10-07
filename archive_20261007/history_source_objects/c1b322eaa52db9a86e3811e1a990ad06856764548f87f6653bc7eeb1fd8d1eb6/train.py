from __future__ import annotations
import argparse, json, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
SEEDS=[42,137,271]
IRON_FEATURES=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TIME_FEATURES=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']

def load_train(data_dir: Path):
    s=pd.read_csv(data_dir/'train_samples.csv')
    f=pd.read_csv(data_dir/'train_features.csv')
    return s.merge(f,on='sample_id',validate='one_to_one'), f

def cat(params, seed):
    return CatBoostRegressor(**params, verbose=False, allow_writing_files=False, thread_count=4, random_seed=seed)

def save_cat(m, p: Path, manifest):
    m.save_model(p)
    b=p.read_bytes(); manifest[p.name]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',required=True)
    ap.add_argument('--model-dir',required=True)
    args=ap.parse_args()
    data_dir=Path(args.data_dir); model_dir=Path(args.model_dir); model_dir.mkdir(parents=True,exist_ok=True)
    D,F=load_train(data_dir)
    manifest={}
    p_direct=dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')
    p_res_v1v2=dict(depth=3,iterations=1400,learning_rate=.03,l2_leaf_reg=12,loss_function='RMSE')
    p_res_v3=dict(depth=2,iterations=1800,learning_rate=.025,l2_leaf_reg=20,loss_function='RMSE')

    all_features=[c for c in F.columns if c!='sample_id']+['spout_no']
    X=D[all_features].to_numpy(float); y=np.log(D.tap_iron.to_numpy(float))
    main_v1=make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,include_bias=False),Ridge(alpha=1.0))
    main_v1.fit(X,y); btr=main_v1.predict(X)
    joblib.dump({'cols':all_features,'main':main_v1},model_dir/'v1_iron_main.joblib')
    for sd in SEEDS:
        m=cat(p_direct,sd); m.fit(X,y); save_cat(m,model_dir/f'v1_iron_direct_seed{sd}.cbm',manifest)
        r=cat(p_res_v1v2,sd); r.fit(X,y-btr); save_cat(r,model_dir/f'v1_iron_residual_seed{sd}.cbm',manifest)

    X=D[IRON_FEATURES].to_numpy(float)
    main_v2=make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,include_bias=False),Ridge(alpha=1.0))
    main_v2.fit(X,y); btr=main_v2.predict(X)
    joblib.dump({'cols':IRON_FEATURES,'main':main_v2},model_dir/'v2_iron_main.joblib')
    for sd in SEEDS:
        m=cat(p_direct,sd); m.fit(X,y); save_cat(m,model_dir/f'v2_iron_direct_seed{sd}.cbm',manifest)
        r=cat(p_res_v1v2,sd); r.fit(X,y-btr); save_cat(r,model_dir/f'v2_iron_residual_seed{sd}.cbm',manifest)

    X=D[TIME_FEATURES].to_numpy(float); yt=np.log(D.tap_time_len.to_numpy(float))
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False)
    A=st.fit_transform(X); sc=StandardScaler(); A=sc.fit_transform(A)
    base=Ridge(alpha=1.0).fit(A,yt); bt=base.predict(A)
    ia,ib=TIME_FEATURES.index('coal_rate'),TIME_FEATURES.index('all_quality')
    sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
    P=sp.fit_transform(X[:,[ia,ib]])
    p=P.shape[1]//2; U,W=P[:,:p],P[:,p:]
    Z=(U[:,:,None]*W[:,None,:]).reshape(len(P),-1)
    sc2=StandardScaler(); Z=sc2.fit_transform(Z)
    pm=Ridge(alpha=100.0).fit(Z,yt-bt)
    mt=bt+pm.predict(Z)
    joblib.dump({'cols':TIME_FEATURES,'st':st,'sc':sc,'base':base,'sp':sp,'sc2':sc2,'pm':pm},model_dir/'v3_time_main.joblib')
    for sd in SEEDS:
        m=cat(p_direct,sd); m.fit(X,yt); save_cat(m,model_dir/f'v3_time_direct_seed{sd}.cbm',manifest)
        r=cat(p_res_v3,sd); r.fit(X,yt-mt); save_cat(r,model_dir/f'v3_time_residual_seed{sd}.cbm',manifest)

    UC=list(dict.fromkeys(IRON_FEATURES+TIME_FEATURES)); X=D[UC].to_numpy(float)
    z=np.log(D.tap_iron.to_numpy(float))-.35*np.log(D.tap_time_len.to_numpy(float))
    for sd in SEEDS:
        m=cat(p_direct,sd); m.fit(X,z); save_cat(m,model_dir/f'v7_latent_c035_seed{sd}.cbm',manifest)

    config={
      'seeds':SEEDS,'iron_features':IRON_FEATURES,'time_features':TIME_FEATURES,'latent_union_features':UC,
      'v1_iron_weights':{'spline_residual':0.65,'direct':0.35},
      'v2_iron_subset_weights':{'spline_residual':0.90,'direct':0.10,'subset':0.70,'v1':0.30},
      'v3_time_weights':{'residual':0.70,'direct':0.30},
      'v7a_weights':{'v3_iron':0.50,'latent':0.50},'latent_c':0.35,
      'cat_direct':p_direct,'cat_res_v1v2':p_res_v1v2,'cat_res_v3':p_res_v3,
      'catboost_version':__import__('catboost').__version__,'sklearn_version':__import__('sklearn').__version__,
      'numpy_version':np.__version__,'pandas_version':pd.__version__
    }
    (model_dir/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    for pth in model_dir.glob('*.joblib'):
        b=pth.read_bytes(); manifest[pth.name]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
    (model_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'status':'ok','model_dir':str(model_dir),'models':len(manifest)},indent=2))
if __name__=='__main__': main()
