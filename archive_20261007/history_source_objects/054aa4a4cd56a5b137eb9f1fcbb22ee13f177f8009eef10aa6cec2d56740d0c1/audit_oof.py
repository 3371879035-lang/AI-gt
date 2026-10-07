from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE/'runtime'))
from oof_operator import read_rows, read_targets, subset, stratified
from runtime.operator_engine import HardOperatorEngine, metric
from runtime.state_tools import digest

def sha_bytes(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', required=True); ap.add_argument('--samples', required=True)
    ap.add_argument('--output', required=True); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); out = Path(a.output).resolve()
    final = json.loads((out/'OOF_COMPLETED.json').read_text(encoding='utf-8'))
    if final.get('status') != 'COMPLETED': raise ValueError('OOF not complete')
    if final.get('result_sha256') != hashlib.sha256(json.dumps({k:v for k,v in final.items() if k!='result_sha256'}, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest():
        raise ValueError('OOF result hash mismatch')
    fit, _ = read_rows(a.features, a.samples)
    folds = stratified(fit['ids'], fit['raw22'], 3, 742)
    rows=[]
    for res in final['results']:
        fi=int(res['fold']); held_idx=folds[fi]; train_idx=sorted(set(range(len(fit['ids'])))-set(held_idx))
        train=subset(fit, train_idx, read_targets(a.samples, [fit['ids'][i] for i in train_idx]))
        held_raw=fit['raw22'][held_idx].clone(); held_y=read_targets(a.samples, [fit['ids'][i] for i in held_idx])
        for name, saved in res['arms'].items():
            armout=out/f'fold{fi}'/name; snap=torch.load(armout/'checkpoint.pt', map_location='cpu', weights_only=False)
            genotype=snap['genotype']; config=snap['immutable']['config']; binding=snap['immutable']['binding']
            e=HardOperatorEngine(train, genotype, config, binding, device=a.device, max_updates=int(config.get('steps',500)))
            e.restore(snap, int(config.get('steps',500)))
            before=digest(e.state()); trainm=e.evaluate()
            e.model.eval()
            with torch.inference_mode(): pred=e.model(held_raw.to(e.device)).detach().cpu()
            e.model.train(); heldm=metric(held_y,pred); after=digest(e.state())
            heldm.update({'prediction_sha256':digest(pred),'state_sha256':after})
            if before != after: raise ValueError(f'state changed fold{fi} {name}')
            if trainm != saved['train_metrics'] or heldm != saved['held_metrics']:
                raise ValueError(f'metric mismatch fold{fi} {name}')
            rows.append({'fold':fi,'arm':name,'checkpoint_sha256':sha_bytes(armout/'checkpoint.pt'),'restore_exact':True,'train_metrics_exact':True,'held_metrics_exact':True,'state_preserved':True})
    audit={'schema':'operator_oof_audit_v1','pass':True,'rows':rows,'source_sha256':final['source_sha256'],'features_sha256':sha_bytes(a.features),'samples_sha256':sha_bytes(a.samples),'result_sha256':final['result_sha256'],'query_features_read':False,'query_truth_present':False,'scientific_retraining_updates':0}
    audit['audit_sha256']=hashlib.sha256(json.dumps(audit, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()
    (out/'AUDIT_COMPLETED.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
