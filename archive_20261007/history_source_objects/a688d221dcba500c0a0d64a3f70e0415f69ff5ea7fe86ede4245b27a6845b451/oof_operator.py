from __future__ import annotations
import argparse,csv,hashlib,json,random,time
from pathlib import Path
import numpy as np, torch

HERE=Path(__file__).resolve().parent
import sys


def sha_bytes(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def idhash(ids): return sha_obj([str(x) for x in ids])
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def process_identity():
    import psutil
    p=psutil.Process()
    return {'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline(),'recorded_utc':time.time()}
def seed_all(seed=742):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def read_rows(features,samples):
    with open(features,encoding='utf-8-sig',newline='') as f: fr=list(csv.DictReader(f))
    # Label-blind pass: retain only sample_id -> spout_no.  Do not
    # materialize tap_iron/tap_time_len for any row before fold training.
    with open(samples,encoding='utf-8-sig',newline='') as f: sr={r['sample_id']:r['spout_no'] for r in csv.DictReader(f)}
    fcols=[c for c in fr[0] if c!='sample_id']
    assert len(fcols)==21
    ids=[]; raw=[]
    for r in fr:
        sid=r['sample_id']; sp=int(sr[sid])-1
        # model category is zero-based; official spout_no is 1/2
        assert sp in (0,1)
        ids.append(sid); raw.append([float(r[c]) for c in fcols]+[float(sp)])
    # Deliberately no target columns are retained here.  Labels are reopened
    # by ID only for the current training fold, and only after training closes
    # for the held fold.
    return {'raw22':torch.tensor(raw,dtype=torch.float32),'ids':ids,'feature_names':fcols+['spout_no'],'scope':'official_train_oof'},fcols

def read_targets(samples, wanted_ids):
    wanted=set(map(str,wanted_ids)); found={}
    with open(samples,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            sid=str(r['sample_id'])
            if sid in wanted:
                found[sid]=[float(r['tap_iron']),float(r['tap_time_len'])]
    assert set(found)==wanted and len(found)==len(wanted)
    return torch.tensor([found[str(i)] for i in wanted_ids],dtype=torch.float32)

def subset(fit,idx,targets):
    return {'raw22':fit['raw22'][idx].clone(),'targets':targets.clone(),'ids':[fit['ids'][int(i)] for i in idx],'feature_names':fit['feature_names'],'scope':'official_train_oof_fold_train'}

def stratified(ids,raw,nfold=3,seed=742):
    rng=np.random.default_rng(seed); folds=[[] for _ in range(nfold)]
    for c in (0.,1.):
        ix=np.flatnonzero(raw[:,21].numpy()==c); rng.shuffle(ix)
        for j,i in enumerate(ix): folds[j%nfold].append(int(i))
    folds=[sorted(x) for x in folds]; assert sum(map(len,folds))==len(ids)
    assert len(set(sum(folds,[])))==len(ids)
    return folds

def hard_metrics(e,held_raw,held_y):
    from state_tools import digest
    from operator_engine import metric
    from operator_engine import metric
    before=digest(e.state()); e.model.eval()
    with torch.inference_mode(): p=e.model(held_raw.to(e.device)).detach().cpu()
    e.model.train(); out=metric(held_y,p); out.update({'prediction_sha256':digest(p),'state_sha256':digest(e.state())})
    assert out['state_sha256']==before
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--features',required=True); ap.add_argument('--samples',required=True); ap.add_argument('--genotypes',required=True); ap.add_argument('--output',required=True); ap.add_argument('--runtime-dir',default=str(HERE/'runtime_source')); ap.add_argument('--steps',type=int,default=500); ap.add_argument('--device',default='cuda'); a=ap.parse_args()
    SRC=Path(a.runtime_dir).resolve(); MODEL_SOURCE=HERE/'source'
    # operator_engine imports mixed_operator from the frozen source tree.
    # Put both explicit directories on sys.path and bind both hash sets.
    sys.path.insert(0,str(MODEL_SOURCE)); sys.path.insert(0,str(SRC))
    from operator_engine import HardOperatorEngine, metric
    from state_tools import digest
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    seed_all(); fit,_=read_rows(a.features,a.samples); folds=stratified(fit['ids'],fit['raw22'])
    config={'seed':742,'steps':int(a.steps),'lr':.001,'betas':[.9,.999],'batch':128,'nfold':3,'split_seed':742,'category':'official_spout_no_minus1','held_truth_loaded_after_training':True}
    src_hash={f'runtime/{p.name}':sha_bytes(p) for p in sorted(SRC.glob('*.py'))}
    src_hash.update({f'source/{p.name}':sha_bytes(p) for p in sorted(MODEL_SOURCE.glob('*.py'))})
    gen_paths=sorted(Path(a.genotypes).glob('*.json')); gen={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in gen_paths if p.stem in ('learned_L500','fixed_product_Lpairs','fixed_spline_residual_Lpairs')}
    assert len(gen)==3,gen.keys()
    gen_hash={k:sha_bytes(Path(a.genotypes)/(k+'.json')) for k in gen}
    ident=process_identity(); ident.update({'features':str(Path(a.features).resolve()),'samples':str(Path(a.samples).resolve()),'device':a.device,'steps':a.steps,'query_features_read':False,'query_truth_present':False}); write(out/'OOF_DRIVER.json',ident)
    write(out/'FOLDS.json',{'schema':'official_train_oof_spout_stratified_v1','seed':742,'folds':[[fit['ids'][i] for i in f] for f in folds],'fold_ids_sha256':[idhash([fit['ids'][i] for i in f]) for f in folds],'all_ids_sha256':idhash(fit['ids']),'features_sha256':sha_bytes(a.features),'samples_sha256':sha_bytes(a.samples)})
    results=[]
    # Each fold is fully trained before held targets are read for evaluation.
    for fi,held_idx in enumerate(folds):
        train_idx=sorted(set(range(len(fit['ids'])))-set(held_idx))
        # This is the only point before training where labels are opened, and
        # only IDs in the current training fold are retained.
        train_targets=read_targets(a.samples,[fit['ids'][i] for i in train_idx])
        train=subset(fit,train_idx,train_targets)
        foldout=out/f'fold{fi}'; foldout.mkdir(exist_ok=True)
        # training packet contains only fold train labels; held targets are not passed to engines
        foldres={'fold':fi,'train_n':len(train_idx),'held_n':len(held_idx),'train_ids_sha256':idhash(train['ids']),'held_ids_sha256':idhash([fit['ids'][i] for i in held_idx]),'arms':{}}
        write(foldout/'TRAINING_INPUT_MANIFEST.json',{'schema':'oof_train_only_v1','fit_sha256':sha_obj({'raw22':digest(train['raw22']),'targets':digest(train['targets']),'ids':train['ids']}),'held_ids_sha256':foldres['held_ids_sha256'],'held_targets_read':False})
        for name,g in gen.items():
            armout=foldout/name; armout.mkdir(exist_ok=True)
            bind={'scope':'official_train_oof','fold':fi,'genotype':name,'train_ids_sha256':foldres['train_ids_sha256'],'held_ids_sha256':foldres['held_ids_sha256'],'source_sha256':src_hash,'genotype_sha256':gen_hash[name],'query_features_read':False,'query_truth_present':False}
            e=HardOperatorEngine(train,g,config,bind,device=a.device,max_updates=a.steps)
            while e.step<a.steps: e.update()
            snap=e.snapshot(); torch.save(snap,armout/'checkpoint.pt')
            trainm=e.evaluate()
            foldres['arms'][name]={'train_metrics':trainm,'checkpoint_sha256':sha_bytes(armout/'checkpoint.pt'),'state_sha256':snap['sha256']}
            del e
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        # Close training before any held target access.
        write(foldout/'TRAINING_CLOSED.json',{'schema':'oof_training_closed_v1','fold':fi,'arms':sorted(foldres['arms']),'closed_at':time.time(),'held_truth_read_before_close':False})
        # Held rows are first materialized here, after all arms are trained.
        held_raw=fit['raw22'][held_idx].clone()
        held_y=read_targets(a.samples,[fit['ids'][i] for i in held_idx])
        for name,g in gen.items():
            armout=foldout/name; snap=torch.load(armout/'checkpoint.pt',map_location='cpu',weights_only=False)
            bind={'scope':'official_train_oof','fold':fi,'genotype':name,'train_ids_sha256':foldres['train_ids_sha256'],'held_ids_sha256':foldres['held_ids_sha256'],'source_sha256':src_hash,'genotype_sha256':gen_hash[name],'query_features_read':False,'query_truth_present':False}
            e=HardOperatorEngine(train,g,config,bind,device=a.device,max_updates=a.steps); e.restore(snap,a.steps)
            hm=hard_metrics(e,held_raw,held_y)
            foldres['arms'][name]['held_metrics']=hm; foldres['arms'][name]['held_truth_loaded_after_training']=True
            del e
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        write(foldout/'RESULT.json',foldres); results.append(foldres)
    # Aggregate only after all held evaluations are complete.
    agg={}
    for name in gen:
        vals=[r['arms'][name]['held_metrics'] for r in results]
        agg[name]={k:float(np.mean([v[k] for v in vals])) for k in ('wmape_iron','wmape_time','local_score')}
        agg[name]['fold_scores']=[v['local_score'] for v in vals]
    final={'schema':'operator_oof_completed_v1','status':'COMPLETED','config':config,'source_sha256':src_hash,'genotype_sha256':gen_hash,'features_sha256':sha_bytes(a.features),'samples_sha256':sha_bytes(a.samples),'folds_sha256':sha_bytes(out/'FOLDS.json'),'results':results,'aggregate_held_metrics':agg,'query_features_read':False,'query_truth_present':False,'training_truth_read_only_within_fold':True}
    final['result_sha256']=sha_obj(final); write(out/'OOF_COMPLETED.json',final)
    print(json.dumps(final,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
