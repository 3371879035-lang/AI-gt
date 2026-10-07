from pathlib import Path
import json,joblib,numpy as np,torch
from dual_tower import DualTower,CAP
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def main():
 r=Path(__file__).resolve().parent/'run'; cap=np.load(CAP,allow_pickle=False); ho=cap['fold_hold_0']; tr=cap['fold_train_0']; d=joblib.load(r/'model.joblib'); m=DualTower(); m.load_state_dict({k:torch.tensor(v) for k,v in d['state_dict'].items()}); x=cap['X_fit'].astype(float); p=cap['parent_fit_oof'].astype(float); xmu,xsd,pmu,psd=d['xmu'],d['xsd'],d['pmu'],d['psd'];
 with torch.no_grad(): rr=m(torch.tensor((x[ho]-xmu)/xsd,dtype=torch.float32),torch.tensor((p[ho]-pmu)/psd,dtype=torch.float32)).numpy(); pred=p[ho]+rr
 y=cap['y_fit'][ho]; parent=p[ho]; out={'schema':'dual_tower_diag_v1_review','hold_count':len(ho),'hold_labels_loaded_after_training':True,'trainer_hold_labels_supplied':False,'iron_wmape':wm(pred[:,0],y[:,0]),'parent_iron_wmape':wm(parent[:,0],y[:,0]),'time_wmape':wm(pred[:,1],y[:,1]),'parent_time_wmape':wm(parent[:,1],y[:,1]),'delta_iron':wm(pred[:,0],y[:,0])-wm(parent[:,0],y[:,0]),'delta_time':wm(pred[:,1],y[:,1])-wm(parent[:,1],y[:,1]),'interpretation':'single fold diagnostic; no candidate'}; (r/'REVIEW.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
