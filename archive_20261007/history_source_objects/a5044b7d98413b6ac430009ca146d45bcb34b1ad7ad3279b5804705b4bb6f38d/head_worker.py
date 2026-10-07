"""Train a single continuous120-epoch head without any query labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,time,traceback,sys
from head_common import read,save,sha,check,identity,offline,packet,verify_runtime,ids_sha
def run(jobpath,resume_from=None):
    jobpath=Path(jobpath).resolve();j=read(jobpath);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    owner=identity();runroot=out/'runs'/(str(owner['pid'])+'_'+str(owner['created']).replace('.','_'))
    runroot.mkdir(parents=True,exist_ok=True)
    ident=dict(**owner,source_path=str(Path(__file__).resolve()),source_sha256=sha(__file__),before_data_or_optimizer=True,resume_requested=resume_from is not None)
    save(runroot/'WORKER.json',ident)
    if not (out/'WORKER.json').exists():save(out/'WORKER.json',ident)
    start=time.monotonic()
    try:
        if (out/'RESULT.json').exists():raise ValueError('Completed training must not be repeated')
        if (out/'FAILED.json').exists() and resume_from is None:raise ValueError('Failed evidence requires explicit bound optimizer/RNG resume')
        if Path(sys.executable).resolve()!=Path('D:/python/python.exe').resolve() or not sys.flags.utf8_mode or not sys.dont_write_bytecode:raise ValueError('Only authorized UTF8 no-bytecode interpreter')
        import torch,numpy as np,head_common,composed_risk_head as head,psutil
        torch.set_num_threads(1);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);offline()
        s=verify_runtime(j['runtime_session_path']);snap=Path(s['snapshot']).resolve()
        for p,n in ((__file__,'head_worker.py'),(head.__file__,'composed_risk_head.py'),(head_common.__file__,'head_common.py')):
            if Path(p).resolve()!=snap/n:raise ValueError('Only frozen loaded worker/head/common modules')
        if s['job_sha256'].get(str(jobpath))!=sha(jobpath):raise ValueError('Frozen job changed')
        if any(k in j for k in ('selection_capsule','selection_y','query_y','outer_y','metric_session_path')):raise ValueError('Truth routing forbidden in worker job')
        if j['stage']!='inner_training' or j['seed']!=261001 or j['risk'] not in (head.SCALED_RISK,head.COMPOSED_RISK):raise ValueError('Only six fixed risk jobs')
        for role in ('optimizer','query'):check(j[role+'_capsule']['path'],j[role+'_capsule']['sha256'])
        fit=packet(j['optimizer_capsule']['path'],('fit_x','fit_y','fit_ids','fit_idx','fit_parent','names'))
        query=packet(j['query_capsule']['path'],('query_x','query_ids','query_parent','names'))
        if set(map(str,fit['fit_ids']))&set(map(str,query['query_ids'])) or not np.array_equal(fit['names'],query['names']):raise ValueError('FIT/query feature or identity boundary')
        origin=next(o for o in s['origins'] if o['fold']==j['fold'])
        if j['origin']!=origin:raise ValueError('Own-FIT origin changed')
        cfg=j['config']
        if cfg['risk']!=j['risk'] or cfg['warm_checkpoint_path']!=origin['warm_checkpoint_path'] or cfg['warm_checkpoint_sha256']!=origin['warm_checkpoint_sha256'] or Path(cfg['warm_source_path']).resolve()!=snap/'distribution.py' or cfg['warm_source_sha256']!=s['sources']['distribution.py']:raise ValueError('Pinned warm/source risk mismatch')
        proof=dict(metadata_path=origin['parent_metadata_path'],metadata_sha256=origin['parent_metadata_sha256'],fit_ids=fit['fit_ids'],fit_idx=fit['fit_idx'],expected_sources=s['cache_sources'])
        head.validate_fit_parent(fit['fit_parent'],fit['fit_x'],proof)
        binding=dict(job_id=j['id'],job_sha256=sha(jobpath),runtime_session_sha256=sha(j['runtime_session_path']),source_hashes=s['sources'],optimizer_capsule_sha256=j['optimizer_capsule']['sha256'],query_capsule_sha256=j['query_capsule']['sha256'],cache_session_sha256=s['cache_session_sha256'],cache_READY_sha256=s['cache_READY_sha256'])
        checkpoints=[];resume_state=None;resume_receipt=None
        if resume_from is not None:
            statepath=Path(resume_from).resolve()
            if not statepath.is_relative_to((out/'checkpoints').resolve()) or statepath.name!='train_state.pt':raise ValueError('Resume only own committed checkpoint training state')
            proofpath=statepath.with_name('CHECKPOINT.json');point=read(proofpath)
            if Path(point['training_state_path']).resolve()!=statepath or point['source_hashes']!=s['sources'] or point['training_binding']!=binding or point['training_state_label_free'] is not True:raise ValueError('Resume source/packet/job binding changed')
            for stem in ('model','prediction','curve','training_state'):check(point[stem+'_path'],point[stem+'_sha256'])
            resume_state=torch.load(statepath,map_location='cpu',weights_only=False)
            epoch=resume_state['completed_epoch']
            for cp in sorted((out/'checkpoints').glob('epoch*/CHECKPOINT.json')):
                p=read(cp)
                if p['epoch']>epoch:raise ValueError('Resume cannot roll back later committed optimizer state')
                if p['source_hashes']!=s['sources'] or p['training_binding']!=binding:raise ValueError('Earlier checkpoint source or packet binding differs')
                for stem in ('model','prediction','curve','training_state'):check(p[stem+'_path'],p[stem+'_sha256'])
                checkpoints.append(p)
            if [p['epoch'] for p in checkpoints]!=list(range(0,epoch+1,10)) or checkpoints[-1]['training_state_sha256']!=point['training_state_sha256']:raise ValueError('Require latest contiguous committed checkpoint, not weight-only restart')
            resume_receipt=dict(parent_checkpoint_path=str(proofpath),parent_checkpoint_sha256=sha(proofpath),training_state_path=str(statepath),training_state_sha256=sha(statepath),completed_epoch=epoch,actual_optimizer_and_RNG_restored=True,training_binding=binding)
            save(runroot/'RESUME.json',resume_receipt)
            # Preserve an interrupted, uncommitted future archive before reuse.
            for directory in (out/'checkpoints').glob('epoch*'):
                if directory.is_dir() and not (directory/'CHECKPOINT.json').exists():
                    target=out/'interrupted_partial_checkpoints'/(directory.name+'_'+str(owner['pid']))
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.resolve().is_relative_to(out.resolve()) or target.exists():raise ValueError('Partial checkpoint preservation target invalid')
                    directory.rename(target)
        elif (out/'checkpoints').exists() and any((out/'checkpoints').iterdir()):
            raise ValueError('Existing checkpoint evidence requires explicit optimizer/RNG resume')
        def archive(model,prediction,row,training_state):
            epoch=int(row['epoch']);directory=out/'checkpoints'/('epoch'+str(epoch).zfill(3));directory.mkdir(parents=True,exist_ok=True)
            modelpath=directory/'model.joblib';model.save(modelpath)
            # Constructor replay may seed Torch; it must not change the live
            # optimizer stream's RNG or the state captured at this checkpoint.
            live_rng=torch.get_rng_state().clone()
            try:restored=head.ComposedRiskHead.load(modelpath);replayed=restored.predict(query['query_x'],query['query_parent'])
            finally:torch.set_rng_state(live_rng)
            if not np.array_equal(prediction,replayed) or not np.isfinite(prediction).all() or (prediction<=0).any() or not np.array_equal(prediction[:,0],query['query_parent'][:,0]):raise ValueError('Checkpoint saved-forward/Iron/validity gate')
            pp=directory/'prediction.npz';np.savez_compressed(pp,query_ids=query['query_ids'],prediction=prediction,parent=query['query_parent'])
            cp=directory/'CURVE.json';save(cp,row)
            statepath=directory/'train_state.pt';torch.save(training_state,statepath)
            stored=torch.load(statepath,map_location='cpu',weights_only=False)
            if stored['completed_epoch']!=epoch or stored['training_binding']!=binding:raise ValueError('Persisted optimizer/RNG state binding changed')
            point=dict(epoch=epoch,model_path=str(modelpath),model_sha256=sha(modelpath),prediction_path=str(pp),prediction_sha256=sha(pp),curve_path=str(cp),curve_sha256=sha(cp),training_state_path=str(statepath),training_state_sha256=sha(statepath),query_ids_sha256=ids_sha(query['query_ids']),source_hashes=s['sources'],saved_forward_exact=True,query_truth_absent=True,training_state_label_free=True,training_binding=binding,actual_optimizer_and_RNG_saved=True)
            save(directory/'CHECKPOINT.json',point);checkpoints.append(point)
        result=head.fit_train_unlabelled(cfg,fit['fit_x'],fit['fit_y'],fit['fit_parent'],query['query_x'],query['query_parent'],fit['names'].tolist(),261001,
            phase='inner_train',fixed_epochs=120,checkpoint_callback=archive,fit_parent_provenance=proof,resume_state=resume_state,training_binding=binding)
        expected=list(range(0,121,10))
        if [q['epoch'] for q in checkpoints]!=expected or result['checkpoint_epochs']!=expected:raise ValueError('All13 actual continuous checkpoints required')
        manifest=out/'CHECKPOINTS.json';save(manifest,dict(job_id=j['id'],completed_epochs=120,checkpoint_epochs=expected,checkpoints=checkpoints,continuous_optimizer_and_RNG=True,query_truth_absent=True,actual_optimizer_and_RNG_archived=True,strict_resume_used=resume_state is not None,resume_receipt=resume_receipt))
        curves=out/'CURVES.json';save(curves,result['curves'])
        rec=dict(status='completed',job_id=j['id'],kind='head',stage='inner_training',fold=j['fold'],risk=j['risk'],seed=261001,job_sha256=sha(jobpath),runtime_session_sha256=sha(j['runtime_session_path']),
            source_hashes=s['sources'],cache_session_sha256=s['cache_session_sha256'],cache_READY_sha256=s['cache_READY_sha256'],completed_epochs=120,
            checkpoint_manifest_path=str(manifest),checkpoint_manifest_sha256=sha(manifest),curves_path=str(curves),curves_sha256=sha(curves),optimizer_capsule=j['optimizer_capsule'],query_capsule=j['query_capsule'],
            optimizer_capsule_sha256=j['optimizer_capsule']['sha256'],query_capsule_sha256=j['query_capsule']['sha256'],
            saved_forward_exact=True,query_truth_physically_absent=True,query_labels_entered_optimizer=False,outer_or_official_truth_read=False,
            checkpoint_selection_performed=False,no_submission_candidate_claim=True,immutable_reference_sha256=result['immutable_reference_sha256'],coupling_initialization_sha256=result['coupling_initialization_sha256'],elapsed_seconds=time.monotonic()-start)
        rec.update(actual_optimizer_and_RNG_archived=True,strict_resume_used=resume_state is not None,resume_receipt=resume_receipt,run_identity_path=str(runroot/'WORKER.json'),run_identity_sha256=sha(runroot/'WORKER.json'))
        save(out/'RESULT.json',rec);return dict(status='completed',job_id=j['id'],RESULT=str(out/'RESULT.json'))
    except Exception:
        failure=dict(job_id=j['id'],traceback=traceback.format_exc(),partial_preserved=True,resume_requested=resume_from is not None)
        save(runroot/'FAILED.json',failure)
        if not (out/'FAILED.json').exists():save(out/'FAILED.json',failure)
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--resume-from');a=p.parse_args();print(run(a.job,a.resume_from))
