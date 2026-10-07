"""Read-only archived-state audit. Never constructs a model or optimizer."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, sys, traceback

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def require(value, reason):
    if not value:
        raise ValueError(reason)

def main(runtime_path):
    # Independent identity is committed before importing tensor libraries or
    # opening runtime/data/artifacts; no master AUDIT_DRIVER is overwritten.
    here = Path(__file__).resolve().parent
    import psutil
    process = psutil.Process()
    identity = dict(pid=os.getpid(), created=process.create_time(), python=sys.executable,
        command_line=process.cmdline(), source_path=str(Path(__file__).resolve()),
        source_sha256=sha(__file__), before_data_or_model_or_optimizer=True,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    driver = here/'STATE_AUDIT_DRIVER.json'
    require(not driver.exists(), 'Independent audit identity already exists; preserve it')
    save(driver, identity)
    require(Path(sys.executable).resolve()==Path('D:/python/python.exe').resolve()
        and sys.flags.utf8_mode and sys.dont_write_bytecode, 'Authorized interpreter flags')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    import numpy as np, torch, joblib
    runtime_path=Path(runtime_path).resolve(); runtime=read(runtime_path)
    snapshot=Path(runtime['snapshot']).resolve()
    require(runtime['schema']=='C063_unlabelled_head_runtime_v2' and runtime['job_count']==6, 'Runtime schema/six-job scope')
    for name, expected in runtime['sources'].items():
        require(sha(snapshot/name)==expected, 'Frozen source mismatch: '+name)
    sys.path.insert(0, str(snapshot))
    import composed_risk_head as kernel
    require(Path(kernel.__file__).resolve()==snapshot/'composed_risk_head.py', 'Loaded frozen hashing kernel')
    vh=kernel._training_value_hash; ah=kernel.array_sha256
    for key in ('cache_session','cache_READY','engineering_gate'):
        require(sha(runtime[key+'_path'])==runtime[key+'_sha256'], 'Runtime origin hash: '+key)
    engineering=read(runtime['engineering_gate_path'])
    def tensor_tree(value):
        if isinstance(value,torch.Tensor): return {'array_sha256':ah(value.detach().cpu().numpy())}
        if isinstance(value,np.ndarray): return {'array_sha256':ah(value)}
        if isinstance(value,dict): return {str(k):tensor_tree(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)): return [tensor_tree(v) for v in value]
        if isinstance(value,np.generic): return value.item()
        return value
    def tree_hash(value):
        return hashlib.sha256(json.dumps(tensor_tree(value),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
    epochs=list(range(0,121,10)); summaries=[]; failures=[]; pairs={}
    required_state={'schema','completed_epoch','optimizer_steps','training_binding','binding','coupling_weights',
        'coupling_state_sha256','optimizer_state_dict','numpy_rng_state','torch_cpu_rng_state','curves','checkpoint_epochs','training_state_sha256'}
    for job_path_string in runtime['jobs']:
        job_path=Path(job_path_string).resolve(); job_id=job_path.stem
        try:
            require(sha(job_path)==runtime['job_sha256'][str(job_path)], 'Frozen job hash')
            job=read(job_path); out=Path(job['out']).resolve(); result_path=out/'RESULT.json'; result=read(result_path)
            require(out.is_relative_to(Path(runtime['root']).resolve()/'artifacts'), 'Own artifact path')
            require(job['id']==job_id and job['stage']=='inner_training' and job['seed']==261001, 'Job identity/phase/seed')
            require(result['status']=='completed' and result['job_id']==job_id and result['completed_epochs']==120, 'Completed result scope')
            require(result['risk']==job['risk'] and result['source_hashes']==runtime['sources'], 'Result risk/sources')
            require(result['runtime_session_sha256']==sha(runtime_path) and result['job_sha256']==sha(job_path), 'Result runtime/job binding')
            for key in ('cache_session_sha256','cache_READY_sha256'):
                require(result[key]==runtime[key], 'Result cache binding')
            for key in ('optimizer_capsule','query_capsule'):
                require(result[key]==job[key] and sha(job[key]['path'])==job[key]['sha256'], 'Capsule file binding')
            require(result['query_labels_entered_optimizer'] is False and result['outer_or_official_truth_read'] is False
                and result['checkpoint_selection_performed'] is False and result['query_truth_physically_absent'] is True, 'Result label-free declarations')
            require(sha(result['checkpoint_manifest_path'])==result['checkpoint_manifest_sha256']
                and sha(result['curves_path'])==result['curves_sha256'], 'Result manifest/curve hashes')
            require(sha(result['run_identity_path'])==result['run_identity_sha256'], 'Worker identity hash')
            identity_worker=read(result['run_identity_path'])
            require(identity_worker['source_sha256']==runtime['sources']['head_worker.py']
                and Path(identity_worker['source_path']).resolve()==snapshot/'head_worker.py'
                and identity_worker['before_data_or_optimizer'] is True, 'Frozen worker first-action identity')
            manifest=read(result['checkpoint_manifest_path']); curves=read(result['curves_path'])
            require(manifest['checkpoint_epochs']==epochs and [p['epoch'] for p in manifest['checkpoints']]==epochs
                and len(curves)==13, 'All13 committed checkpoints')
            with np.load(job['optimizer_capsule']['path'],allow_pickle=False) as packet:
                require(set(packet.files)=={'fit_x','fit_y','fit_ids','fit_idx','fit_parent','names'}, 'Only FIT optimizer capsule schema')
                fit={key:packet[key] for key in packet.files}
            with np.load(job['query_capsule']['path'],allow_pickle=False) as packet:
                require(set(packet.files)=={'query_x','query_ids','query_parent','names'}, 'Query capsule contains no truth')
                query={key:packet[key] for key in packet.files}
            n=len(fit['fit_x']); batches=int(np.ceil(n/256))
            require(not set(map(str,fit['fit_ids'])) & set(map(str,query['query_ids']))
                and np.array_equal(fit['names'],query['names']), 'FIT/query identity and names boundary')
            array_binding={key:ah(value) for key,value in [('FIT_x',fit['fit_x']),('FIT_y',fit['fit_y']),
                ('FIT_parent',fit['fit_parent']),('query_x',query['query_x']),('query_parent',query['query_parent'])]}
            origin=next(item for item in runtime['origins'] if item['fold']==job['fold'])
            require(job['origin']==origin, 'Own FIT origin contract')
            for stem in ('warm_checkpoint','warm_metadata','parent_metadata'):
                require(sha(origin[stem+'_path'])==origin[stem+'_sha256'], 'Origin file hash: '+stem)
            proof=kernel.validate_fit_parent(fit['fit_parent'],fit['fit_x'],dict(metadata_path=origin['parent_metadata_path'],
                metadata_sha256=origin['parent_metadata_sha256'],fit_ids=fit['fit_ids'],fit_idx=fit['fit_idx'],expected_sources=runtime['cache_sources']))
            warm=torch.load(origin['warm_checkpoint_path'],map_location='cpu',weights_only=True)
            warm_hash=tree_hash(warm)
            binding=dict(job_id=job_id,job_sha256=sha(job_path),runtime_session_sha256=sha(runtime_path),source_hashes=runtime['sources'],
                optimizer_capsule_sha256=job['optimizer_capsule']['sha256'],query_capsule_sha256=job['query_capsule']['sha256'],
                cache_session_sha256=runtime['cache_session_sha256'],cache_READY_sha256=runtime['cache_READY_sha256'])
            require(kernel._caller_training_binding(binding)==binding, 'Identity-only caller binding')
            random=np.random.default_rng(261001); previous_epoch=0; previous_weights=None; first_binding=None; first_names=None
            weight_changes=moment_nonzero=moment_tensor_count=state_count=0; moved_names=set(); state_hashes=[]; numpy_hashes=[]; torch_hashes=[]
            parameter_schema=None; initial_weights=None; previous_moments=None; moment_changes=0
            for point,curve in zip(manifest['checkpoints'],curves):
                epoch=point['epoch']; directory=out/'checkpoints'/('epoch'+str(epoch).zfill(3))
                require(read(directory/'CHECKPOINT.json')==point, 'Committed checkpoint matches manifest')
                require(point['source_hashes']==runtime['sources'] and point['training_binding']==binding
                    and point['training_state_label_free'] is True and point['actual_optimizer_and_RNG_saved'] is True, 'Point provenance/state gate')
                for stem in ('model','prediction','curve','training_state'):
                    require(Path(point[stem+'_path']).resolve().parent==directory and sha(point[stem+'_path'])==point[stem+'_sha256'], 'Checkpoint artifact hash/path: '+stem)
                require(read(point['curve_path'])==curve, 'Curve file matches result curve')
                state=torch.load(point['training_state_path'],map_location='cpu',weights_only=True)
                require(set(state)==required_state and state['schema']=='C063_unlabelled_training_state_v1', 'State exact schema')
                require(vh({k:v for k,v in state.items() if k!='training_state_sha256'})==state['training_state_sha256'], 'State internal digest')
                require(state['completed_epoch']==epoch and state['optimizer_steps']==epoch*batches
                    and state['checkpoint_epochs']==list(range(0,epoch+1,10)) and state['curves']==curves[:epoch//10+1], 'Continuous epoch/step/prefix')
                b=state['binding']; require(state['training_binding']==binding and b['training_binding']==binding, 'State caller/job/packet binding')
                require(b['config']==job['config'] and b['seed']==261001 and b['risk']==job['risk'] and b['phase']=='inner_train'
                    and b['fixed_epochs']==120 and b['names']==fit['names'].tolist() and b['array_bindings']==array_binding, 'State config/FIT/query binding')
                require(b['source_bindings']==dict(head_source_sha256=runtime['sources']['composed_risk_head.py'],
                    original_source_sha256=runtime['sources']['warm_channel_coupling_original.py'],warm_source_sha256=runtime['sources']['distribution.py'],
                    warm_checkpoint_sha256=origin['warm_checkpoint_sha256']) and b['parent_binding']==proof, 'State frozen source/OOF origin binding')
                normalization=dict(warm_center=[float(v) for v in warm['center']],warm_scale=[float(v) for v in warm['scale']],
                    loss_scale=float(fit['fit_y'][:,1].mean()),lower=float(fit['fit_y'][:,1].min()*.25),upper=float(fit['fit_y'][:,1].max()*4))
                require(b['normalization']==normalization and b['runtime_versions']==dict(torch=str(torch.__version__),numpy=str(np.__version__)), 'FIT normalization/runtime versions')
                if first_binding is None: first_binding=b
                require(b==first_binding and b['immutable_reference_sha256']==result['immutable_reference_sha256']
                    and b['coupling_initialization_sha256']==result['coupling_initialization_sha256'], 'Immutable full binding across13 points')
                weights=state['coupling_weights']; require(list(weights)==['projection','head.weight','head.bias'], 'Same actual C063 parameter order')
                schema={k:(list(v.shape),str(v.dtype)) for k,v in weights.items()}
                if parameter_schema is None: parameter_schema=schema
                require(schema==parameter_schema and all(v.device.type=='cpu' and v.dtype==torch.float32 and torch.isfinite(v).all() for v in weights.values()), 'Finite CPU fixed-shape weights')
                c_hash=hashlib.sha256(''.join(k+ah(v.detach().numpy()) for k,v in weights.items()).encode()).hexdigest()
                require(c_hash==state['coupling_state_sha256']==curve['coupling_state_sha256'], 'Actual tensor/curve weight digest')
                if epoch==0:
                    initial_weights={k:v.clone() for k,v in weights.items()}
                    require(c_hash==result['coupling_initialization_sha256'] and torch.count_nonzero(weights['head.weight'])==0
                        and torch.count_nonzero(weights['head.bias'])==0, 'Actual zero-head epoch0 initialization')
                else:
                    for name in weights:
                        if not torch.equal(weights[name],previous_weights[name]): weight_changes+=1; moved_names.add(name)
                previous_weights={k:v.clone() for k,v in weights.items()}
                opt=state['optimizer_state_dict']; require(set(opt)=={'state','param_groups'} and len(opt['param_groups'])==1, 'Actual AdamW state schema')
                group=opt['param_groups'][0]
                expected=dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01,amsgrad=False,maximize=False,
                    foreach=None,capturable=False,differentiable=False,fused=None,decoupled_weight_decay=True,params=[0,1,2])
                if 'decoupled_weight_decay' not in group: expected.pop('decoupled_weight_decay')
                require(group==expected, 'Fixed AdamW options/parameter order')
                require(set(opt['state'])==({0,1,2} if epoch else set()), 'All coupling moments or empty epoch0')
                for index,name in enumerate(weights):
                    if not epoch: continue
                    m=opt['state'][index]; require(set(m)=={'step','exp_avg','exp_avg_sq'}, 'AdamW moment schema')
                    step=m['step']; require(isinstance(step,torch.Tensor) and step.device.type=='cpu' and step.ndim==0
                        and torch.isfinite(step) and float(step)==epoch*batches, 'Actual AdamW tensor step matches epoch/FIT batches')
                    for field in ('exp_avg','exp_avg_sq'):
                        v=m[field]; require(v.device.type=='cpu' and v.dtype==weights[name].dtype and v.shape==weights[name].shape
                            and torch.isfinite(v).all() and (field!='exp_avg_sq' or (v>=0).all()), 'Complete finite AdamW moments')
                        moment_tensor_count+=1; moment_nonzero+=int(torch.count_nonzero(v)>0)
                opt_hash=vh(opt)
                if previous_moments is not None and opt_hash!=previous_moments: moment_changes+=1
                previous_moments=opt_hash
                for unused_epoch in range(previous_epoch,epoch): random.permutation(n)
                previous_epoch=epoch
                require(state['numpy_rng_state']==random.bit_generator.state and b['numpy_bit_generator']=='PCG64', 'Independent exact NumPy permutation consumption')
                cpu_rng=state['torch_cpu_rng_state']; require(cpu_rng.device.type=='cpu' and cpu_rng.dtype==torch.uint8 and cpu_rng.ndim==1
                    and cpu_rng.shape==torch.get_rng_state().shape, 'Real CPU Torch RNG schema')
                generator=torch.Generator(device='cpu'); generator.set_state(cpu_rng)
                require(torch.equal(generator.get_state(),cpu_rng), 'Torch RNG state accepted by isolated generator')
                for key,value in [('optimizer_state_sha256',opt),('numpy_rng_state_sha256',state['numpy_rng_state']),('torch_cpu_rng_state_sha256',cpu_rng)]:
                    require(curve[key]==vh(value), 'Curve actual optimizer/RNG digest: '+key)
                require(curve['epoch']==epoch and curve['risk']==job['risk'] and curve['optimizer_steps_at_checkpoint']==epoch*batches
                    and curve['immutable_reference_sha256']==result['immutable_reference_sha256'], 'Curve risk/reference/update count')
                for key in ('original_expert_parameters_frozen','parent_constants_without_optimizer_gradients','checkpoint_predictions_without_query_targets','continuous_optimizer_and_RNG'):
                    require(curve[key] is True,'Curve label-free/freeze declarations')
                model=joblib.load(point['model_path']); require(model['schema']=='warm_channel_coupling_v1', 'Saved model schema')
                ms=model['state']; require(ms['config']==job['config'] and ms['names']==b['names'] and ms['seed']==261001 and ms['epochs']==epoch,
                    'Saved model exact config/epoch')
                require(set(model['weights'])==set(weights) and all(ah(model['weights'][k])==ah(weights[k].numpy()) for k in weights), 'Saved model matches actual optimizer weights')
                require(tree_hash(ms['checkpoint'])==warm_hash and ms['loss_scale']==normalization['loss_scale'] and ms['lower']==normalization['lower']
                    and ms['upper']==normalization['upper'], 'Archived frozen warm state and FIT bounds unchanged')
                state_count+=1; state_hashes.append(state['training_state_sha256']); numpy_hashes.append(vh(state['numpy_rng_state'])); torch_hashes.append(vh(cpu_rng))
            require(state_count==13 and weight_changes==36 and moved_names==set(weights) and moment_changes==12 and moment_nonzero==moment_tensor_count==72,
                'Every10-epoch interval moves all3 coupling tensors and complete moments')
            summary=dict(job_id=job_id,fold=job['fold'],risk=job['risk'],checkpoints_verified=state_count,fit_sample_count=n,
                optimizer_updates_per_epoch=batches,completed_epochs=120,final_optimizer_steps=120*batches,
                coupling_parameters=len(weights),changed_parameter_intervals=weight_changes,optimizer_state_transition_count=moment_changes,
                nonzero_moment_tensor_count=moment_nonzero,distinct_numpy_rng_states=len(set(numpy_hashes)),distinct_torch_cpu_rng_states=len(set(torch_hashes)),
                result_sha256=sha(result_path),checkpoint_manifest_sha256=sha(result['checkpoint_manifest_path']),state_digest_chain_sha256=vh(state_hashes),
                initialization_sha256=result['coupling_initialization_sha256'],final_coupling_sha256=c_hash,
                immutable_reference_sha256=result['immutable_reference_sha256'],FIT_array_bindings_sha256=vh(array_binding),
                completed_without_resume=result['strict_resume_used'] is False,recorded_worker_elapsed_seconds=result['elapsed_seconds'],status='PASS')
            summaries.append(summary); pairs.setdefault(job['fold'],[]).append((summary,initial_weights))
        except Exception as exc:
            failures.append(dict(job_id=job_id,error_type=type(exc).__name__,error=str(exc)))
    pair_count=0
    for fold,items in pairs.items():
        if len(items)!=2:
            failures.append(dict(fold=fold,error='Expected both fixed risks'));continue
        a,wa=items[0];b,wb=items[1]
        good=(a['initialization_sha256']==b['initialization_sha256'] and a['immutable_reference_sha256']==b['immutable_reference_sha256']
            and a['FIT_array_bindings_sha256']==b['FIT_array_bindings_sha256'] and all(torch.equal(wa[k],wb[k]) for k in wa))
        if good: pair_count+=1
        else: failures.append(dict(fold=fold,error='Same-FIT risk pair reference/initialization/input mismatch'))
    report=dict(schema='C063_independent_archived_state_semantics_review_v1',status='PASS' if not failures and len(summaries)==6 else 'FAIL',
        runtime_sha256=sha(runtime_path),audit_source_sha256=sha(__file__),audit_driver_sha256=sha(driver),frozen_source_hashes=runtime['sources'],
        jobs_verified=len(summaries),training_states_verified=sum(s['checkpoints_verified'] for s in summaries),same_FIT_same_init_pairs_verified=pair_count,
        total_final_optimizer_updates=sum(s['final_optimizer_steps'] for s in summaries),engineering_gate_sha256=runtime['engineering_gate_sha256'],
        checks=dict(state_file_and_internal_digests=True,config_source_FIT_query_parent_packet_bindings=True,
            all_AdamW_tensor_steps_and_full_moments=True,actual_coupling_saved_model_tensor_motion=True,immutable_warm_and_normalization=True,
            exact_local_NumPy_permutation_consumption=True,Torch_CPU_RNG_schema_and_curve_hashes=True,continuous_checkpoint_prefixes=True),
        no_fit_optimizer_or_forward_called=True,no_outer_or_official_labels_opened=True,no_frozen_files_modified=True,
        optimization_trajectory_reconstructed=False,
        interpretation='Archived real tensor/moment/RNG states and exact bindings are mutually consistent with all fixed FIT updates. Wall time is not an update proof. This is a read-only state consistency audit, not optimization trajectory reconstruction or external execution attestation.',
        reference_scope='Immutable reference digest is checked across all points and both risks. Frozen warm arrays, FIT input hashes and normalization are independently checked; warm forward activation reference is not recomputed in this audit.',
        torch_rng_interpretation='Constant Torch CPU RNG is permitted: this fixed bilinear direct head has no dropout; training permutations consume its actual local NumPy PCG64 generator.',
        jobs=summaries,failures=failures)
    if failures:
        for key in report['checks']: report['checks'][key]=False
    save(here/'STATE_SEMANTICS_REVIEW.json',report)
    print(json.dumps(dict(status=report['status'],jobs=report['jobs_verified'],states=report['training_states_verified'],pairs=pair_count,
        total_final_optimizer_updates=report['total_final_optimizer_updates'],report_sha256=sha(here/'STATE_SEMANTICS_REVIEW.json'),failures=failures),ensure_ascii=False))
    return 0 if report['status']=='PASS' else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--runtime',required=True)
    args=parser.parse_args();raise SystemExit(main(args.runtime))
