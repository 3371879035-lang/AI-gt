from __future__ import annotations
from core import *
import argparse
ROOT=Path(__file__).resolve().parents[1]

def summarize(stage):
    dest=ROOT/'results'/stage
    rows=[];all_preds={};ys=[]
    for i in range(5):
        fd=dest/f'fold{i}';a=np.load(fd/'anchors.npz');ys.append(a['y'])
        foldpred={k:a[k] for k in ['V2','V3','V4','V5','V6','V7A'] if k in a.files}
        for p in sorted(fd.glob('*_predictions.npz')):foldpred.update(dict(np.load(p)))
        refscore=metrics(a['y'],a['V7A'])['score']
        for name,pred in foldpred.items():
            info=metrics(a['y'],pred);rows.append(dict(stage=stage,fold=i,candidate=name,gain=info['score']-refscore,**info))
            all_preds.setdefault(name,[]).append(pred)
    frames=pd.DataFrame(rows);frames.to_csv(dest/'all_fold_scores.csv',index=False)
    Y=np.concatenate(ys);summary=[]
    for name,preds in all_preds.items():
        if len(preds)!=5:continue
        g=frames.loc[frames.candidate==name,'gain'].to_numpy();P=np.concatenate(preds)
        info=metrics(Y,P);summary.append(dict(candidate=name,mean_gain=g.mean(),std_gain=g.std(ddof=1),min_gain=g.min(),max_gain=g.max(),wins=int((g>1e-12).sum()),selection_stat=g.mean()-.25*g.std(ddof=1),**info))
    S=pd.DataFrame(summary).sort_values('selection_stat',ascending=False)
    S.to_csv(dest/'leaderboard.csv',index=False)
    return S

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');a=p.parse_args();print(summarize(a.stage).head(25).to_string(index=False))
