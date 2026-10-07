from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

SEEDS=[42,137,271]
CS=[0.25,0.35,0.45]
IC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TC=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IC+TC))
PARAMS=dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')

def sha(path):
    h=hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--v3-result', required=True)
    ap.add_argument('--out-dir', default='reproduced_v7')
    args=ap.parse_args()
    d=Path(args.data_dir); out=Path(args.out_dir); models=out/'models'
    out.mkdir(parents=True,exist_ok=True); models.mkdir(exist_ok=True)
    S=pd.read_csv(d/'train_samples.csv'); F=pd.read_csv(d/'train_features.csv')
    TS=pd.read_csv(d/'test_samples.csv'); TF=pd.read_csv(d/'test_features.csv')
    D=S.merge(F,on='sample_id',validate='one_to_one')
    T=TS.merge(TF,on='sample_id',validate='one_to_one')
    v3=pd.read_csv(args.v3_result)
    assert v3.sample_id.astype(str).tolist()==TS.sample_id.astype(str).tolist()
    X=D[UC].to_numpy(float); Xt=T[UC].to_numpy(float)
    yi=D.tap_iron.to_numpy(float); yt=D.tap_time_len.to_numpy(float)
    pred_time=v3.pred_tap_time_len.to_numpy(float)
    latent={}; manifest={}
    for c in CS:
        target=np.log(yi)-c*np.log(yt)
        zhat=np.zeros(len(T))
        for seed in SEEDS:
            m=CatBoostRegressor(verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed,**PARAMS)
            m.fit(X,target)
            zhat += m.predict(Xt)/len(SEEDS)
            p=models/f'latent_c{c:.2f}_seed{seed}.cbm'
            m.save_model(p)
            manifest[p.name]={'sha256':sha(p),'bytes':p.stat().st_size,'c':c,'seed':seed}
        latent[c]=np.exp(zhat+c*np.log(pred_time))
    v7a_iron=.50*v3.pred_tap_iron.to_numpy(float)+.50*latent[0.35]
    v7b_family=np.mean(np.vstack([latent[c] for c in CS]),axis=0)
    v7b_iron=.50*v3.pred_tap_iron.to_numpy(float)+.50*v7b_family
    for name,iron in [('V7A_SBCO_w50_c35',v7a_iron),('V7B_MGM_latfam_w50',v7b_iron)]:
        pd.DataFrame({'sample_id':TS.sample_id.astype(str),'pred_tap_iron':iron,'pred_tap_time_len':pred_time}).to_csv(out/f'{name}.csv',index=False,float_format='%.10f')
    (out/'MODEL_MANIFEST.json').write_text(json.dumps({'params':PARAMS,'models':manifest},indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
