"""Full-data export of frozen R19B/R20; archived Time is explicitly preserved."""
from harness import *
from export_checks import *
import argparse,csv,zipfile,joblib

def cell(function,name):
    return dict(zip(function.__code__.co_freevars,[c.cell_contents for c in function.__closure__]))[name]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('variant',choices=['three','five']);args=parser.parse_args()
    out=ROOT/('full_'+args.variant);out.mkdir(exist_ok=False)
    import torch
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    sys.path.insert(0,str(REPO/'work/v20y_final_20260926'))
    import core
    train=core.read_train(REPO/'work/v20y_final_20260926/data');test=core.read_test(REPO/'work/v20y_final_20260926/data')
    names=core.ALL_FEATURES;x=train[names].to_numpy(float);y=train[['tap_iron','tap_time_len']].to_numpy(float);xe=test[names].to_numpy(float)
    assert_feature_rows(x,names);assert_feature_rows(xe,names)
    assert len(x)==2754 and len(xe)==322
    source='work/structural_dream_20260927_r19b_oof_mix/neural.py' if args.variant=='three' else 'work/structural_dream_20260927_r20_mechanisms/oof5.py'
    tree_source='work/structural_dream_20260927_r17_roots/neural.py'
    champion=REPO/'work/structural_dream_20260927_r03_submission/submission/result.csv'
    frozen_paths=[REPO/source,REPO/tree_source,REPO/'CURRENT_BEST.json',REPO/'SUBMISSION_LEDGER.csv',champion]+list((REPO/'work/v20y_final_20260926').glob('*.py'))+list((REPO/'work/v20y_final_20260926/data').glob('*.csv'))
    hashes={p.relative_to(REPO).as_posix():digest(p) for p in frozen_paths}
    write(out/'FROZEN.json',dict(source=source,hashes=hashes,variant=args.variant,seed=260927,full_train_rows=2754,target='iron',time_source='exact existing ProductAugmented CSV, not a newly trained Time network',selection_status='export pool, not yet selected; no official score'))
    module=load(REPO/source);start=time.time()
    with threadpool_limits(limits=1):pred,meta=module.fit_predict({},x,y,xe,seed=260927,feature_names=names)
    np.savez_compressed(out/'TRAINING_EVIDENCE.npz',**{k:v for k,v in meta.items() if isinstance(v,np.ndarray)})
    write(out/'FIT_METADATA.json',json_meta(meta))
    baseline=module.fit_baseline(x,y,names);baseline_model=cell(baseline,'model')
    base=baseline(xe);assert np.allclose(base,meta['baseline_predictions'],rtol=0,atol=1e-8)
    joblib.dump(baseline_model,out/'V20Y.joblib')
    roots=load(REPO/tree_source);p=roots.validate_recipe(dict(family='soft_tree',shared=False));tree_predictions=[];reload_predictions=[]
    for state in meta['final_tree_states']:
        seed=state['seed'];epochs=state['selected_epochs']
        with threadpool_limits(limits=1):infer,m=roots.tree_stage(x,y,p,seed,fixed_epochs=epochs)
        assert m['fitted_state_sha256']==state['fitted_state_sha256'],'Final tree refit differs'
        model=cell(infer,'model');decode=cell(infer,'decode');center=cell(infer,'c');scale=cell(infer,'s')
        tc=cell(decode,'tc');ts=cell(decode,'ts')
        pack=dict(state_dict=model.state_dict(),recipe=p,feature_names=names,center=center.tolist(),scale=scale.tolist(),target_center=tc.tolist(),target_scale=ts.tolist(),seed=seed,epochs=epochs)
        fn=out/f'tree_{seed}.pt';torch.save(pack,fn);tree_predictions.append(infer(xe))
        loaded=torch.load(fn,weights_only=True,map_location='cpu')
        rebuilt=roots.tree_model(len(names),loaded['recipe'],seed,np.zeros((len(names)+1,2)))
        rebuilt.load_state_dict(loaded['state_dict']);rebuilt.eval()
        xx=torch.tensor(np.clip((xe-np.asarray(loaded['center']))/np.asarray(loaded['scale']),-12,12),dtype=torch.float32)
        with torch.no_grad():z=torch.exp((torch.tensor(loaded['target_center'])+torch.tensor(loaded['target_scale'])*rebuilt(xx)).clamp(-20,20)).numpy().astype(float)
        reload_predictions.append(z)
    original_tree=np.mean(tree_predictions,0);loaded_tree=np.mean(reload_predictions,0)
    assert np.array_equal(original_tree,loaded_tree)
    assert np.array_equal(original_tree,meta['candidate_predictions'])
    loaded_base=joblib.load(out/'V20Y.joblib').predict(module.baseline_frame(xe,names))
    alpha=meta['alpha'];iron=(1-alpha)*loaded_base[:,0]+alpha*loaded_tree[:,0]
    assert np.allclose(iron,pred[:,0],rtol=0,atol=1e-8)
    with champion.open(newline='',encoding='utf-8-sig') as f:original=list(csv.reader(f));header=original[0];rows=original[1:]
    assert header==['sample_id','pred_tap_iron','pred_tap_time_len']
    output=assemble_fields(rows,iron,test.sample_id.tolist());csvpath=out/'result.csv'
    with csvpath.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(output)
    numeric=np.array([[float(r[1]),float(r[2])] for r in output]);previous=[];checked=[]
    for path in sorted((REPO/'work').rglob('result.csv')):
        if out in path.parents:continue
        try:
            with path.open(newline='',encoding='utf-8-sig') as f:old=list(csv.reader(f))
            if old[0]==header and len(old)==323 and [r[0] for r in old[1:]]==test.sample_id.tolist():
                previous.append(np.array([[float(r[1]),float(r[2])] for r in old[1:]]));checked.append(path.relative_to(REPO).as_posix())
        except (ValueError,IndexError,UnicodeError):continue
    assert_new_prediction(numeric,previous)
    for path,h in hashes.items():assert digest(REPO/path)==h,'Frozen bytes changed'
    zpath=out/f'R{19 if args.variant=="three" else 20}_IronOOF{3 if args.variant=="three" else 5}_ProductTime_322.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:z.write(csvpath,'result.csv')
    with zipfile.ZipFile(zpath) as z:assert z.namelist()==['result.csv'] and z.testzip() is None and z.read('result.csv')==csvpath.read_bytes()
    report=dict(variant=args.variant,alpha=alpha,seconds=time.time()-start,rows=322,csv_sha256=digest(csvpath),zip_sha256=digest(zpath),zip_name=zpath.name,numeric_duplicate_check_count=len(previous),checked_previous_predictions=checked,model_reload_max_abs=float(np.max(np.abs(iron-pred[:,0]))),tree_reload_exact=True,time_fields_exact=True,official_score=None,submitted=False,weights_saved=True,weights_scope='Iron predictor only; Time column preserved from frozen historical submission',additional_serialization_refits='One V20Y and two final-epoch soft trees, all equality checked')
    write(out/'VERIFICATION.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
