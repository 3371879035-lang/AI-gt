from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor

def load_cat(path):
    m=CatBoostRegressor(); m.load_model(path); return m

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',required=True)
    ap.add_argument('--model-dir',required=True)
    ap.add_argument('--output',default='result.csv')
    args=ap.parse_args(); data=Path(args.data_dir); md=Path(args.model_dir)
    ts=pd.read_csv(data/'test_samples.csv'); tf=pd.read_csv(data/'test_features.csv')
    T=ts.merge(tf,on='sample_id',validate='one_to_one')
    cfg=json.loads((md/'config.json').read_text()); seeds=cfg['seeds']

    b=joblib.load(md/'v1_iron_main.joblib'); X=T[b['cols']].to_numpy(float); base=b['main'].predict(X)
    direct=np.zeros(len(T)); resid=np.zeros(len(T))
    for sd in seeds:
        direct += np.exp(load_cat(md/f'v1_iron_direct_seed{sd}.cbm').predict(X))/len(seeds)
        resid += np.exp(base+load_cat(md/f'v1_iron_residual_seed{sd}.cbm').predict(X))/len(seeds)
    v1_iron=.65*resid+.35*direct

    b=joblib.load(md/'v2_iron_main.joblib'); X=T[b['cols']].to_numpy(float); base=b['main'].predict(X)
    direct=np.zeros(len(T)); resid=np.zeros(len(T))
    for sd in seeds:
        direct += np.exp(load_cat(md/f'v2_iron_direct_seed{sd}.cbm').predict(X))/len(seeds)
        resid += np.exp(base+load_cat(md/f'v2_iron_residual_seed{sd}.cbm').predict(X))/len(seeds)
    subset=.90*resid+.10*direct
    v3_iron=.70*subset+.30*v1_iron

    b=joblib.load(md/'v3_time_main.joblib'); cols=b['cols']; X=T[cols].to_numpy(float)
    A=b['sc'].transform(b['st'].transform(X)); bv=b['base'].predict(A)
    ia,ib=cols.index('coal_rate'),cols.index('all_quality')
    P=b['sp'].transform(X[:,[ia,ib]]); p=P.shape[1]//2; U,W=P[:,:p],P[:,p:]
    Z=(U[:,:,None]*W[:,None,:]).reshape(len(P),-1); Z=b['sc2'].transform(Z)
    mv=bv+b['pm'].predict(Z)
    direct=np.zeros(len(T)); resid=np.zeros(len(T))
    for sd in seeds:
        direct += np.exp(load_cat(md/f'v3_time_direct_seed{sd}.cbm').predict(X))/len(seeds)
        resid += np.exp(mv+load_cat(md/f'v3_time_residual_seed{sd}.cbm').predict(X))/len(seeds)
    v3_time=.70*resid+.30*direct

    UC=cfg['latent_union_features']; X=T[UC].to_numpy(float); zhat=np.zeros(len(T))
    for sd in seeds:
        zhat += load_cat(md/f'v7_latent_c035_seed{sd}.cbm').predict(X)/len(seeds)
    latent=np.exp(zhat+.35*np.log(v3_time))
    iron=.50*v3_iron+.50*latent
    out=pd.DataFrame({'sample_id':ts.sample_id.astype(str),'pred_tap_iron':iron,'pred_tap_time_len':v3_time})
    assert len(out)==322 and out.sample_id.is_unique and np.isfinite(out.iloc[:,1:].to_numpy()).all()
    out.to_csv(args.output,index=False,float_format='%.10f')
    print(args.output)
if __name__=='__main__': main()
