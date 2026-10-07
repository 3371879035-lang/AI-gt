"""Build TWO NEW probe candidates from tonight's methods (never submitted): 
   A: CatBoost(MAE) on engineered +ratio features  -> iron blended at w=0.05
   B: LightGBM(L1) on +all engineered features     -> iron blended at w=0.05
Time column = the official-scored best time column (E235xmed18130, byte-identical)."""
import numpy as np, csv, io, json, zipfile, hashlib
from pathlib import Path
D=Path(r'Z:\repro_repo\work\v20y_final_20260926\data'); OUT=Path(r'D:\AI+钢铁1')
tr=list(csv.DictReader(open(D/'train_samples.csv',encoding='utf-8-sig')))
fr=list(csv.DictReader(open(D/'train_features.csv',encoding='utf-8-sig')))
te=list(csv.DictReader(open(D/'test_samples.csv',encoding='utf-8-sig')))
fe=list(csv.DictReader(open(D/'test_features.csv',encoding='utf-8-sig')))
FN=[c for c in fr[0].keys() if c!='sample_id']
def build(samp,feat):
    m={r['sample_id']:r for r in samp}
    X=np.array([[float(r[c]) for c in FN]+[float(m[r['sample_id']]['spout_no'])] for r in feat])
    y=None
    if 'tap_iron' in m[feat[0]['sample_id']]:
        y=np.array([[float(m[r['sample_id']]['tap_iron']),float(m[r['sample_id']]['tap_time_len'])] for r in feat])
    return X,y,[r['sample_id'] for r in feat]
X,Y,ids=build(tr,fr); XE,_,idsE=build(te,fe)
print("train",X.shape,"test",XE.shape,"ids match kit:",idsE==[str(x) for x in json.loads((Path(r'Z:\REPRO_KIT_POOL141')/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))])
def eng(X,kind):
    out=[X]
    if kind in ('+ratio','+all'): out.append((X[:,3]/np.maximum(60*X[:,0],1e-6))[:,None])
    if kind=='+all': out += [(X[:,11]-X[:,8])[:,None],(X[:,15]-X[:,13])[:,None]]
    return np.hstack(out)
from catboost import CatBoostRegressor
import lightgbm as lgb
inc=np.array([float(x) for x in (Path(r'Z:\REPRO_KIT_POOL141')/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
assert [r[0] for r in rd[1:]]==idsE
best_time=np.array([float(r[2]) for r in rd[1:]])
cands={}
# --- candidate A: CatBoost MAE on +ratio
Xa=eng(X,'+ratio'); XEa=eng(XE,'+ratio')
mA=CatBoostRegressor(iterations=700,depth=4,learning_rate=0.04,l2_leaf_reg=6,loss_function='MAE',random_seed=11,thread_count=8,verbose=0,allow_writing_files=False)
mA.fit(Xa,Y[:,0]); pa=mA.predict(XEa)
# --- candidate B: LightGBM L1 on +all
Xb=eng(X,'+all'); XEb=eng(XE,'+all')
mB=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.03,num_leaves=31,min_child_samples=20,subsample=0.85,subsample_freq=1,colsample_bytree=0.8,n_jobs=8,random_state=22,verbose=-1)
mB.fit(Xb,Y[:,0]); pb=mB.predict(XEb)
for tag,raw,w in (("DREAMCAT05",pa,0.05),("DREAMLGB05",pb,0.05)):
    c=raw-(raw.mean()-inc.mean())
    iron=(1-w)*inc+w*c
    csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
    q=OUT/("%s_result.csv"%tag); q.write_text(csvtxt,encoding="utf-8",newline="")
    z=OUT/("求放过_%s_bf_tap_predict_round2.zip"%tag)
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    z2=OUT/("求放过_%s_verify_bf_tap_predict_round2.zip"%tag)
    with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    h=hashlib.sha256(z.read_bytes()).hexdigest(); h2=hashlib.sha256(z2.read_bytes()).hexdigest()
    inner=hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()
    print("\n%s: iron mean %.3f max|d| %.3f | time mean %.6f | zip %s | inner %s | deterministic %s"%(
        tag,iron.mean(),np.abs(iron-inc).max(),best_time.mean(),h,inner,h==h2))