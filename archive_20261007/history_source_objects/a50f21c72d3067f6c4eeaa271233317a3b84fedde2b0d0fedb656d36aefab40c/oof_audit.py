from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, torch

def sha_bytes(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def idhash(ids): return sha_obj([str(x) for x in ids])
def read_base(features,samples):
    with open(features,encoding='utf-8-sig',newline='') as f: fr=list(csv.DictReader(f))
    with open(samples,encoding='utf-8-sig',newline='') as f: sr={r['sample_id']:r for r in csv.DictReader(f)}
    cols=[c for c in fr[0] if c!='sample_id']; ids=[]; raw=[]
    for r in fr:
        sid=r['sample_id']; sp=int(sr[sid]['spout_no'])-1; assert sp in (0,1)
        ids.append(sid); raw.append([float(r[c]) for c in cols]+[float(sp)])
    return {'raw22':torch.tensor(raw,dtype=torch.float32),'ids':ids,'feature_names':cols+['spout_no']}
def read_targets(samples,wanted):
    wanted=list(map(str,wanted)); ws=set(wanted); found={}
    with open(samples,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['sample_id'] in ws: found[r['sample_id']]=[float(r['tap_iron']),float(r['tap_time_len'])]
    assert set(found)==ws
    return torch.tensor([found[s] for s in wanted],dtype=torch.float32)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',required=True); ap.add_argument('--features',required=True); ap.add_argument('--samples',required=True); ap.add_argument('--runtime-dir',required=True); a=ap.parse_args()
    run=Path(a.run).resolve(); sys.path.insert(0,str(Path(a.runtime_dir).resolve()))
    from operator_engine import HardOperatorEngine, metric
    from state_tools import digest
    comp=json.loads((run/'OOF_COMPLETED.json').read_text(encoding='utf-8'))
    base=read_base(a.features,a.samples); id_to_i={s:i for i,s in enumerate(base['ids'])}
    rows=[]
    for fi in range(3):
        fo=run/f'fold{fi}'; fr=json.loads((fo/'RESULT.json').read_text(encoding='utf-8'))
        assert (fo/'TRAINING_CLOSED.json').is_file()
        held_ids=json.loads((run/'FOLDS.json').read_text(encoding='utf-8'))['folds'][fi]
        held_idx=[id_to_i[s] for s in held_ids]; train_idx=sorted(set(range(len(base['ids'])))-set(held_idx))
        train_ids=[base['ids'][i] for i in train_idx]; held_raw=base['raw22'][held_idx]; held_y=read_targets(a.samples,held_ids)
        train_targets=read_targets(a.samples,train_ids); train={'raw22':base['raw22'][train_idx].clone(),'targets':train_targets,'ids':train_ids,'feature_names':base['feature_names'],'scope':'official_train_oof_fold_train'}
        for name,item in fr['arms'].items():
            ao=fo/name; cp=ao/'checkpoint.pt'; assert sha_bytes(cp)==item['checkpoint_sha256']
            snap=torch.load(cp,map_location='cpu',weights_only=False); genotype=snap['genotype']; imm=snap['immutable']; cfg=imm['config']; binding=imm['binding']
            e=HardOperatorEngine(train,genotype,cfg,binding,device='cuda',max_updates=int(snap['state']['step'])); e.restore(snap,int(snap['state']['step']))
            before=digest(e.state()); e.model.eval()
            with torch.inference_mode(): pred=e.model(held_raw.to(e.device)).detach().cpu()
            e.model.train(); after=digest(e.state()); assert before==after
            m=metric(held_y,pred); expected=item['held_metrics']
            assert m=={k:expected[k] for k in ('wmape_iron','wmape_time','local_score')}
            rows.append({'fold':fi,'arm':name,'checkpoint_sha256':sha_bytes(cp),'restore_exact':True,'held_metrics_exact':True,'prediction_sha256':digest(pred),'state_preserved':True})
    audit={'schema':'operator_oof_audit_v1','pass':True,'rows':rows,'identity':{'pid':os.getpid(),'created':time.time(),'exe':sys.executable,'cmdline':sys.argv},'scientific_retraining_updates':0,'query_features_read':False,'query_truth_present':False,'result_sha256':sha_bytes(run/'OOF_COMPLETED.json'),'features_sha256':sha_bytes(a.features),'samples_sha256':sha_bytes(a.samples)}
    write(run/'AUDIT_COMPLETED.json',audit); print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
