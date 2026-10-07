import json, hashlib, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'remote_package'
NPZ=Path(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz')
LAM=0.3; C=.35; SEED=260927
NAMES=None

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wmape(p,y): return np.mean(np.abs(p-y),axis=0)/np.mean(np.abs(y),axis=0)
def features(X,names,fit_state=None):
    d={n:X[:,i].astype(float) for i,n in enumerate(names)}; eps=1e-6
    raw=np.column_stack([
      d['upper_press_diff']-d['lower_press_diff'],
      d['lower_press_diff']/(np.abs(d['total_press_diff'])+eps),
      d['upper_press_diff']/(np.abs(d['total_press_diff'])+eps),
      d['hot_air_temp']-d['furnace_throat_temp'],
      d['fuel_rate']/(np.abs(d['all_quality'])+eps),
      d['coke_rate']/(np.abs(d['all_quality'])+eps),
      d['coal_rate']/(np.abs(d['coke_rate'])+eps),
      d['air_volume']/(np.abs(d['oxygen'])+eps),
    ])
    # fixed source-backed pressure interactions, using scaled first-stage columns
    if fit_state is None:
        mu=raw.mean(0); sd=raw.std(0); sd=np.where(sd<1e-12,1.,sd)
    else: mu,sd,qmu,qsd=fit_state
    z=(raw-mu)/sd
    extras=np.column_stack([z[:,1]*z[:,5], z[:,2]*z[:,5], z[:,0]*z[:,6]])
    # center and scale the complete basis only using fit rows
    q=np.column_stack([z,extras])
    if fit_state is None:
        qmu=q.mean(0); qsd=q.std(0); qsd=np.where(qsd<1e-12,1.,qsd)
        return (q-qmu)/qsd,(mu,sd,qmu,qsd)
    mu0,sd0,qmu,qsd=fit_state
    return (q-qmu)/qsd,(mu0,sd0,qmu,qsd)
def fit_map(X,y,p,names):
    # map latent residuals using parent predictions p
    B,s=features(X,names)
    u=np.log(y[:,1])-np.log(p[:,1]); v=(np.log(y[:,0])-C*np.log(y[:,1]))-(np.log(p[:,0])-C*np.log(p[:,1]))
    A=np.column_stack([np.ones(len(B)),B]); H=A.T@A; H[1:,1:]+=LAM*np.eye(B.shape[1])
    cu=np.linalg.solve(H,A.T@u); cv=np.linalg.solve(H,A.T@v)
    return (cu,cv,s)
def pred_map(X,p,names,m):
    cu,cv,s=m; B,_=features(X,names,s); A=np.column_stack([np.ones(len(B)),B]); du=A@cu; dv=A@cv
    out=np.column_stack([p[:,0]*np.exp(dv+C*du), p[:,1]*np.exp(du)])
    return out
def run(dev):
    z=np.load(NPZ,allow_pickle=True); X=z['X'].astype(float); y=z['y'].astype(float); names=[str(x) for x in z['names']]
    pp=np.load(DATA/'parents_w07'/f'dev{dev}'/'predictions.npz',allow_pickle=True)
    tr=np.asarray(pp['train_idx']); va=np.asarray(pp['valid_idx']); ptrain=np.asarray(pp['train_oof'],float); pvalid=np.asarray(pp['valid_pred'],float)
    ia,ib=train_test_split(np.arange(len(tr)),test_size=.2,random_state=SEED)
    mi=fit_map(X[tr[ia]],y[tr[ia]],ptrain[ia],names); pi=pred_map(X[tr[ib]],ptrain[ib],names,mi)
    inner_gain=(wmape(pvalid[:0],y[va[:0]]) if False else wmape(ptrain[ib],y[tr[ib]])-wmape(pi,y[tr[ib]]) )
    # fixed gate; no threshold tuning
    gate=bool(np.all(inner_gain>0))
    if gate:
        mf=fit_map(X[tr],y[tr],ptrain,names); cand=pred_map(X[va],pvalid,names,mf); gain=wmape(pvalid,y[va])-wmape(cand,y[va])
    else:
        mf=None; cand=pvalid.copy(); gain=np.zeros(2)
    out={'schema':'dual_latent_orthogonal_v1','dev':dev,'inner_gain_iron':float(inner_gain[0]),'inner_gain_time':float(inner_gain[1]),'inner_gate':gate,'outer_gain_iron':float(gain[0]),'outer_gain_time':float(gain[1]),'wmape_parent':wmape(pvalid,y[va]).tolist(),'wmape_candidate':wmape(cand,y[va]).tolist(),'prediction_sha256':hashlib.sha256(np.asarray(cand).tobytes()).hexdigest()}
    np.savez_compressed(ROOT/f'dev{dev}_dual_latent_predictions.npz',valid_idx=va,parent=pvalid,candidate=cand,truth=y[va])
    (ROOT/f'dev{dev}_dual_latent_RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out,indent=2)); return out
if __name__=='__main__':
 import sys
 run(int(sys.argv[1]))


