from core import *
from additive import AdditiveCandidate
import argparse,time,joblib,concurrent.futures,traceback
ROOT=Path(__file__).resolve().parents[1]
def work(args):
    stage,fold,specs=args;t0=time.monotonic();dest=ROOT/'results'/stage/f'fold{fold}'
    D=read_train(ROOT/'data');saved=np.load(dest/'anchors.npz');a=joblib.load(dest/'anchor.joblib')
    tr=D.iloc[saved['tr']];va=D.iloc[saved['va']];base={k:saved[k] for k in ['V3','V6','V7A']};y=saved['y'];score=metrics(y,base['V7A'])['score']
    rows=[];preds={};errors=[]
    for s in specs:
        try:
            m=AdditiveCandidate(s,a).fit(tr);raw=m.raw(va,base)
            for w in s['weights']:
                p=base['V7A'].copy();p[:,s['target']]=(1-w)*p[:,s['target']]+w*raw
                name=f"{s['name']}__w{w:g}";info=metrics(y,p);rows.append(dict(stage=stage,fold=fold,branch='additive',candidate=name,gain=info['score']-score,**info));preds[name]=p
        except Exception as e:errors.append(dict(spec=s,exception=repr(e),traceback=traceback.format_exc()))
    pd.DataFrame(rows).to_csv(dest/'additive_metrics.csv',index=False);np.savez_compressed(dest/'additive_predictions.npz',**preds)
    (dest/'additive_errors.json').write_text(json.dumps(errors,indent=2))
    return dict(stage=stage,fold=fold,recipes=len(specs),scores=len(rows),errors=len(errors),pid=os.getpid(),seconds=time.monotonic()-t0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',default='screen');p.add_argument('--workers',type=int,default=4);p.add_argument('--config',default='docs/additive_frozen.json');a=p.parse_args()
    specs=json.loads((ROOT/a.config).read_text());logs=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(work,(a.stage,i,specs)) for i in range(5)]
        for f in concurrent.futures.as_completed(fs):r=f.result();logs.append(r);print(json.dumps(r),flush=True)
    (ROOT/'results'/a.stage/'additive_execution.json').write_text(json.dumps(logs,indent=2))
