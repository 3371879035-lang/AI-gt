from common import *
import argparse,subprocess,traceback,types
def main(arm,cold=False):
    if arm not in ('aligned','shuffled'):raise ValueError('arm')
    gate,preimport=bind_before_import()
    import numpy as np,psutil
    mod=load(MODEL_SOURCE/'corruption_origin.py','_corruption_actual');folder=REPORTS/arm;folder.mkdir(parents=True,exist_ok=True);minimum=preimport;rssmax=0.;tick=time.monotonic();last=tick
    def reserve():
        nonlocal minimum,rssmax,last
        if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Owned STOP')
        now=available_gib();minimum=min(minimum,now);rssmax=max(rssmax,psutil.Process().memory_info().rss/2**30)
        if now<5:raise MemoryError('Runtime5GiB')
        if time.monotonic()-last>=45:last=time.monotonic();print(json.dumps(dict(arm=arm,alive_seconds=last-tick,min_available_gib=minimum)),flush=True)
    if cold:
        model=mod.Model.load(folder/'refit_model.pt');pred=model.predict(np.load(folder/'outer_X.npy'),np.load(folder/'outer_parent.npy'));np.save(folder/'fresh.npy',pred);reserve();write(folder/'FRESH_RESOURCE.json',dict(preimport_available_gib=preimport,min_available_gib=minimum,max_rss_gib=rssmax));return
    with (folder/'RUN_STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(seed=2026100301,source_sha256=SOURCE_HASH),f)
    write(folder/'ROOT_GATE_SNAPSHOT.json',gate)
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2' or meta.get('full_training_weights_used') is not False:raise ValueError('parent legality')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(x)!=protocol['rows']:raise ValueError('schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')};parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('partition')
    adapter=load(ROOT/'service_objective/teacher_adapter.py','_corruption_selective');y=adapter.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all():raise ValueError('outer labels')
    worker=load(ROOT/'worker_template.py','_corruption_original');phases={};fit_calls=0
    def instrument(*args,**kwargs):
        nonlocal fit_calls
        if args[0]!={'arm':arm} or args[7]!=2026100301:raise ValueError('fixed config seed')
        stage='selection' if kwargs.get('selection_y') is not None else 'refit'
        if stage in phases or fit_calls>=2:raise ValueError('finite2fit')
        if stage=='refit':mod.validate({'arm':arm},2026100301,kwargs['selected_settings'])
        fit_calls+=1;start=time.monotonic();before=available_gib();kwargs['callback']=reserve;out=mod.fit_predict(*args,**kwargs);reserve()
        phases[stage]=dict(seconds=time.monotonic()-start,pre_available_gib=before,min_available_gib=minimum,max_rss_gib=rssmax,pretraining_epochs=len(out['pretraining_curves']),supervised_epochs=out['curves'][-1]['epoch'],fit_rows=len(args[1]),query_rows=len(args[4]))
        write(folder/(stage+'_curves.json'),dict(curves=out['curves'],pretraining_curves=out['pretraining_curves'],initial_hash=out['initial_hash'],pretrain_hash=out['pretrain_hash'],settings=out['selected_settings'],phase=phases[stage]));return out
    selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),{'arm':arm},x,y,parents,names,indices,2026100301,callback=reserve)
    if fit_calls!=2 or not np.isnan(y[va]).all():raise ValueError('budget outer')
    states={}
    for tag,out,rows in [('selection',selected,a),('refit',final,tr)]:
        model=out['model'];prep=mod.Prep(x[rows],names);z=prep.transform(x[rows]);flags=dict(prep_own_fit=np.array_equal(prep.transform(x[rows]),model.prep.transform(x[rows])),digest_own_fit=hashlib.sha256(z.tobytes()).hexdigest()==model.fit_digest,center_own_fit=model.center==float(np.median(y[rows,1])),scale_own_fit=model.scale==max(float(y[rows,1].std()),1e-3))
        if not all(flags.values()):raise ValueError('own fit prep')
        model.save(folder/(tag+'_model.pt'));states[tag]=dict(checks=flags,fit_state=jsonable(out['fit_state']),fit_indices=rows.tolist(),pretrained_encoder={k:v.numpy().tolist() for k,v in out['pretrained_encoder'].items()})
        corrupted,mask,donors=mod.corrupt(z,np.random.default_rng(2026100301+701));fake=mod.shuffled_labels(mask,np.random.default_rng(2026100301+702));np.savez(folder/(tag+'_private_corruption.npz'),corrupted=corrupted,actual_mask=mask,shuffled_mask=fake,donors=donors)
        first=out['pretraining_curves'][0]
        if first['corrupted_sha256']!=hashlib.sha256(corrupted.tobytes()).hexdigest() or (donors<0).any() or (donors>=len(rows)).any():raise ValueError('fit donor binding')
        if first['labels_sha256']!=hashlib.sha256((mask if arm=='aligned' else fake).tobytes()).hexdigest():raise ValueError('label binding')
        write(folder/(tag+'_fit_state.json'),states[tag]);reserve()
    domains={}
    for tag,model,rows in [('selection_fit',selected['model'],a),('selection_inner',selected['model'],b),('refit_fit',final['model'],tr),('refit_outer_features',final['model'],va)]:
        domains[tag]=model.diagnostics(x[rows]);np.save(folder/(tag+'_raw_Time.npy'),model.raw_predict(x[rows]));reserve()
    numeric=load(MODEL_SOURCE/'numeric_contracts.py','_corruption_numeric');FD={}
    for tag,out,rows in [('selection',selected,a),('refit',final,tr)]:
        FD[tag]=dict(served=numeric.check_served(out['model'],x[rows][:32]),fixed_pretext=numeric.check_pretext(mod,out['model'],x[rows][:64]));reserve()
    same=mod.Model.load(folder/'refit_model.pt').predict(x[va],parents['valid_pred'])
    if not np.array_equal(same,final['prediction']) or not np.array_equal(same[:,0],parents['valid_pred'][:,0]) or not np.isfinite(same).all() or (same<=0).any():raise ValueError('cold finite Iron')
    np.save(folder/'prediction.npy',same);np.save(folder/'outer_X.npy',x[va]);np.save(folder/'outer_parent.npy',parents['valid_pred']);reserve()
    if available_gib()<5.9:raise RuntimeError('DEFERRED_FRESH_RAM')
    cp=subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--arm',arm,'--cold'],capture_output=True,text=True,encoding='utf-8');write(folder/'COLD_PROCESS.json',dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
    if cp.returncode or not np.array_equal(np.load(folder/'fresh.npy'),same):raise ValueError('fresh cold')
    bind_before_import(check_ram=False);reserve()
    report=dict(status='ENGINEERING_COMPLETE_LOCAL_ONLY',arm=arm,source_sha256=SOURCE_HASH,source_before_after_equal=True,selected_settings=selected['selected_settings'],selection_W07_inner_min=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean()),cold_initial_inner_min=selected['curves'][0]['selection_time_mae_min'],selected_inner_min=float(np.abs(selected['prediction'][:,1]-y[b,1]).mean()),selection_curves=selected['curves'],refit_curves=final['curves'],fit_states=states,actual_domains=domains,phase_reports=phases,same_process_bitwise=True,fresh_process_bitwise=True,Iron_bitwise=True,outer_targets_decoded=False,outer_scored=False,actual_fits=fit_calls,actual_total_epochs=sum(v['pretraining_epochs']+v['supervised_epochs'] for v in phases.values()),min_available_gib=minimum,max_rss_gib=rssmax,seconds=time.monotonic()-tick,core_cap=20,reserved_logical_cores=2,native_threads=1)
    report['actual_target_free_FD']=FD;write(folder/'REPORT.json',report);print(json.dumps(dict(status=report['status'],arm=arm)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['aligned','shuffled'],required=True);p.add_argument('--cold',action='store_true');args=p.parse_args()
    try:main(args.arm,args.cold)
    except Exception as e:write(REPORTS/args.arm/'ERROR.json',dict(status='FAIL_CLOSED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),outer_scored=False));raise
