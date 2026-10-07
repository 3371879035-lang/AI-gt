"""Bounded FIT-only equations/control gate. No query labels or optimization.

The single 64-row block uses stored canonical FIT keys, not a recomputation of
the old batch64 FIT metric. All its IDs are removed from every support row.
No new selection/FIT predictive score is calculated by this engineering gate.
"""
from pathlib import Path
import ast,copy,datetime,hashlib,json,os,pickle,sys,time,traceback
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import psutil

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def require(condition,message):
    if not condition:raise ValueError(message)

def main():
    own=psutil.Process()
    identity=dict(pid=own.pid,created=own.create_time(),exe=own.exe(),cmdline=own.cmdline())
    root=Path(__file__).resolve().parent
    driver=dict(identity=identity,source=str(Path(__file__).resolve()),source_sha256=sha(__file__),
        captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='three fixed FIT engineering blocks',
        query_truth_opened=False,optimizer_updates=0)
    save(root/'ACTUAL_FIT_GATE_DRIVER.json',driver)
    started=time.perf_counter()
    report=dict(schema='source_bound_frozen_geometry_actual_FIT_response_gate_v1',status='running',
        identity=identity,driver_source_sha256=driver['source_sha256'],passed=False,folds=[],
        query_labels_read=False,owninner_truth_read=False,outer_truth_read=False,original689_read=False,
        new_owninner_metric_computed=False,new_predictive_FIT_metric_computed=False,
        official_reward_used=False,optimizer_updates=0,encoder_updates=0,teacher_updates=0,
        production_job_started=False,source_frozen=False,
        scope='one canonical-cache FIT query block of64 per fixed selected rawTime geometry; no optimization rebuild',
        historical_local_linear_estimator=True,new_algorithm_claim=False,ridge=.1,temperature=2.,key_dim=64,
        intercept_penalized=False,FIT_query_chunk_entirely_excluded=True,
        canonical_cache_keys_not_original_batch64_metric_keys=True)
    out=root/'ACTUAL_FIT_RESPONSE_GATE.json';alias=root/'ACTUAL_FIT_ENGINEERING_GATE.json'
    save(out,report);save(alias,report)
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        rank=root.parent/'rank_geometry_recovery_v1'
        proposal_path=rank/'DEEP_DECODER_CAUSAL_PROPOSAL.json'
        proposal=json.loads(proposal_path.read_text(encoding='utf-8'))
        refs=proposal['minimum_finite_branch']['fixed_geometry']
        require([(r['fold'],r['completed_selected_step']) for r in refs]==[('dev0',20480),('dev1',16384),('dev2',1280)],'Exactly three existing fixed selected geometries')
        session_path=rank/'SESSION.json';session=json.loads(session_path.read_text(encoding='utf-8'))
        snapshot=Path(session['snapshot'])
        local_sources={n:sha(root/n) for n in ('response.py','test_response.py')}
        tests=json.loads((root/'TESTS.json').read_text(encoding='utf-8'))
        require(tests['passed'] and tests['test_count']==15 and all(tests['source_hashes'][n]==v for n,v in local_sources.items()),'Final15toy source binding')
        old_sources=refs[0]['source_hashes']
        for name,h in old_sources.items():require(sha(snapshot/name)==h,'Frozen original source '+name)
        require(all(r['source_hashes']==old_sources for r in refs),'Common actual frozen source')
        report.update(source_hashes=local_sources,original_sources=old_sources,
            proposal_path=str(proposal_path),proposal_sha256=sha(proposal_path),
            original_SESSION_path=str(session_path),original_SESSION_sha256=sha(session_path),
            TESTS_sha256=sha(root/'TESTS.json'))
        sys.path.insert(0,str(snapshot))
        import model,common,adapter
        sys.path.insert(0,str(root))
        import response
        for module,name in ((model,'model.py'),(common,'common.py'),(adapter,'adapter.py')):
            require(Path(module.__file__).resolve()==(snapshot/name).resolve(),'Canonical pickle module '+name)
        historical=root.parent.parent/'bold_search_20261002/local_linear_origin_v11/snapshot/llf_model.py'
        historical_sha=sha(historical)
        require(historical_sha=='553f31a7078aea675c9cf49f9954715ea76c5ad60cf5ab7fc6a464bf9bd54d91','ActualV11source')
        tree=ast.parse(historical.read_text(encoding='utf-8'))
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='local_solve')
        namespace={'np':np};exec(compile(ast.Module(body=[function],type_ignores=[]),str(historical),'exec'),namespace)
        v11=namespace['local_solve']
        report['historical_normal_equation']=dict(path=str(historical),sha256=historical_sha,
            function='local_solve(linear=True, loss=l2, ridge=.1)',equivalence='Centered moments eliminate the unpenalized intercept; same normalized weights and fixed slope ridge')
        for ref in refs:
            fold_start=time.perf_counter();fold=ref['fold']
            result_path=Path(ref['source_RESULT']);folder=result_path.parent
            result=json.loads(result_path.read_text(encoding='utf-8'))
            model_path=folder/'model.pkl';checkpoint_path=folder/'checkpoint.pkl'
            packet_ref=session['plans'][fold]['origin_packets']['absolute_time'];data_path=Path(packet_ref['path'])
            require(sha(result_path)==ref['source_RESULT_sha256'],'Actualresult binding')
            require(sha(model_path)==ref['model_sha256']==result['model_sha256'],'Savedmodel binding')
            require(sha(checkpoint_path)==ref['checkpoint_sha256']==result['checkpoint_sha256'],'Savedcheckpoint binding')
            require(sha(folder/'prediction.npz')==ref['constant_prediction_sha256']==result['prediction_sha256'],'Savedconstant prediction hash only')
            require(sha(data_path)==ref['data_sha256']==packet_ref['sha256']==result['data_sha256'],'Bounddata bytes')
            require(result['sources']==old_sources and result['config']['risk']=='rnc' and result['config']['origin']=='absolute_time' and result['completed_steps']==ref['completed_selected_step'],'Fixedactualconfig')
            with data_path.open('rb') as handle:
                with np.load(handle,allow_pickle=False) as data:
                    require(set(data.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical unlabelled query packet')
                    # The query arrays are deliberately not accessed.
                    x_fit=data['fit_x'].copy();y_fit=data['fit_y'].copy();fit_ids=data['fit_ids'].copy()
            memory=pickle.loads(model_path.read_bytes())
            require(type(memory) is adapter.Model,'Trusted exactsource Model')
            require(memory.config==result['config'] and memory.completed_steps==ref['completed_selected_step'],'Model metadata')
            ordered=np.argsort(fit_ids,kind='stable')
            require(np.array_equal(memory.memory_ids,fit_ids[ordered]) and np.array_equal(memory.memory_x,x_fit[ordered],equal_nan=True) and np.array_equal(memory.memory_y,y_fit[ordered]),'ActualFIT content and roles')
            require(not set(memory.memory_ids)&set(memory.query_ids),'All saved query roles absentFIT')
            require(np.isnan(memory.memory_x[:,23]).all(),'AbsoluteTime parentTime physicallyNaN')
            require(np.array_equal(memory.unit,y_fit.mean(0)),'FIT-only officialunits')
            require(torch.equal(memory.memory_target,torch.tensor(memory.memory_y[:,1:2]/memory.unit[1],dtype=torch.float32)),'LiteralactualFIT target scale')
            parameter=model.state_hash(memory.net.state_dict())
            require(parameter==result['latest_parameter_sha256']==memory.key_cache_parameter_sha256,'Currentparameter cache binding')
            require(memory.pre.digest()==result['preprocessing_sha256'],'FrozenFITpreprocess')
            require(isinstance(memory.key_cache,torch.Tensor) and memory.key_cache.shape==(len(fit_ids),64),'Complete64Dcanonicalcache')
            before=adapter.tree_hash(dict(network=memory.net.state_dict(),cache=memory.key_cache,values=memory.memory_target,
                raw=memory.memory_x,labels=memory.memory_y,ids=memory.memory_ids,unit=memory.unit,
                rng=memory.rng.bit_generator.state,pre=memory.pre.digest(),steps=memory.completed_steps,net_training=memory.net.training))
            torch_rng=torch.get_rng_state().clone();numpy_rng=copy.deepcopy(np.random.get_state())
            keys=memory.key_cache;values=memory.memory_target;ids=memory.memory_ids
            qkeys=keys[:64].clone();qids=ids[:64].copy()
            binding=dict(source_RESULT_sha256=ref['source_RESULT_sha256'],checkpoint_sha256=ref['checkpoint_sha256'],
                model_sha256=ref['model_sha256'],data_sha256=ref['data_sha256'],fold=fold,
                encoder_step=ref['completed_selected_step'],source_hashes=old_sources,target_space='absolute_time',
                unit_sha256=response._tensor_digest(memory.unit))
            decoder=response.FrozenGeometryResponse(keys,values,ids,binding)
            mask=model.id_allowed_mask(qids,ids,excluded_support_ids=qids)
            require(mask.shape==(64,len(ids)) and not mask[:,:64].any() and mask[:,64:].all(),'Whole64querychunkexcluded')
            control_start=time.perf_counter()
            original_mean,weights=model.literal_kernel(qkeys,keys,values,T=2.,mask=mask)
            mean,constant_diag=decoder.predict_fit_chunk(qkeys,qids,mode='constant')
            constant_seconds=time.perf_counter()-control_start
            require(torch.equal(mean,original_mean) and mean.numpy().tobytes()==original_mean.numpy().tobytes(),'Samekernel constant bitexact')
            solve_start=time.perf_counter();local,local_diag=decoder.predict_fit_chunk(qkeys,qids,mode='local_linear')
            local_seconds=time.perf_counter()-solve_start
            require(torch.isfinite(local).all() and local_diag['max_stationarity']<=1e-9,'Finite actual normal equations')
            z=keys.double().numpy();t=values.double().numpy();a=weights.numpy();q=qkeys.double().numpy()
            displacements=[];shrinktraces=[];mineigs=[];maxeigs=[];condition=[];ranks=[]
            for query,weight in zip(q,a):
                mu=(weight[:,None]*z).sum(0)/weight.sum();zc=z-mu
                covariance=zc.T@(weight[:,None]*zc);covariance=.5*(covariance+covariance.T)
                eigen=np.linalg.eigvalsh(covariance)
                displacements.append(float(np.linalg.norm(query-mu)))
                shrinktraces.append(float((eigen/(eigen+.1)).sum()))
                mineigs.append(float(eigen[0]));maxeigs.append(float(eigen[-1]));ranks.append(int(np.linalg.matrix_rank(covariance)))
                condition.append(float((eigen[-1]+.1)/(eigen[0]+.1)))
            independent,old_diag=v11(z,t[:,0],a[0],q[0],linear=True,loss='l2',ridge=.1)
            normal_error=abs(independent-float(local[0,0]))
            require(normal_error<=1e-9,'Actual V11 normal-equation equivalence')
            # Only fixed synthetic response values over the actual keys; no new
            # label content, calibration, objective selection, or optimization.
            zero=response.FrozenGeometryResponse(keys,torch.zeros_like(values),ids,binding)
            zero_constant,_=zero.predict_fit_chunk(qkeys[:1],qids[:1],mode='constant')
            zero_local,_=zero.predict_fit_chunk(qkeys[:1],qids[:1],mode='local_linear')
            require(torch.count_nonzero(zero_constant)==0 and torch.count_nonzero(zero_local)==0,'Samekernel zeroresponse conserved')
            constant_values=response.FrozenGeometryResponse(keys,torch.full_like(values,7.25),ids,binding)
            conserved_constant,_=constant_values.predict_fit_chunk(qkeys[:1],qids[:1],mode='constant')
            conserved_local,_=constant_values.predict_fit_chunk(qkeys[:1],qids[:1],mode='local_linear')
            conservation_error=float((conserved_local-conserved_constant).abs().max())
            require(conservation_error<=1e-10,'Freeintercept commonresponse conservation')
            after=adapter.tree_hash(dict(network=memory.net.state_dict(),cache=memory.key_cache,values=memory.memory_target,
                raw=memory.memory_x,labels=memory.memory_y,ids=memory.memory_ids,unit=memory.unit,
                rng=memory.rng.bit_generator.state,pre=memory.pre.digest(),steps=memory.completed_steps,net_training=memory.net.training))
            require(before==after and torch.equal(torch_rng,torch.get_rng_state()),'Baseparameter/cache/memory/TorchRNG unchanged')
            after_numpy=np.random.get_state()
            require(numpy_rng[0]==after_numpy[0] and np.array_equal(numpy_rng[1],after_numpy[1]) and numpy_rng[2:]==after_numpy[2:],'NumPyRNG unchanged')
            require(sha(model_path)==ref['model_sha256'] and sha(checkpoint_path)==ref['checkpoint_sha256'] and sha(data_path)==ref['data_sha256'],'Filesunchanged')
            row=dict(fold=fold,selected_step=ref['completed_selected_step'],source_RESULT=str(result_path),source_RESULT_sha256=ref['source_RESULT_sha256'],
                data_path=str(data_path),data_sha256=ref['data_sha256'],model_path=str(model_path),model_sha256=ref['model_sha256'],
                checkpoint_path=str(checkpoint_path),checkpoint_sha256=ref['checkpoint_sha256'],
                constant_prediction_sha256=ref['constant_prediction_sha256'],keycache_sha256=response._tensor_digest(keys),
                currentparameter_sha256=parameter,preprocessing_sha256=memory.pre.digest(),memory_digest=decoder.frozen_digest,
                FIT_ID_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),FIT_target_sha256=response._tensor_digest(values),
                FIT_rows=len(ids),block_rows=64,allowed_support=len(ids)-64,
                constant_byteexact=True,zero_response_conserved=True,constant_response_conservation_max_error=conservation_error,
                V11_independent_normal_equation_max_error=normal_error,V11_stationarity=old_diag['stationarity'],
                stationarity=local_diag['max_stationarity'],kernel_mass_max_error=local_diag['kernel_mass_max_error'],
                slope_norm_mean=local_diag['mean_slope_norm'],signed_weight_negative_mass_mean=local_diag['mean_negative_mass'],
                signed_weight_L1_max=local_diag['max_signed_weight_L1'],
                displacement_norm_mean=float(np.mean(displacements)),displacement_norm_max=float(np.max(displacements)),
                covariance_rank_min=min(ranks),covariance_rank_max=max(ranks),covariance_eigenvalue_min=min(mineigs),
                covariance_eigenvalue_max=max(maxeigs),ridge_shrink_trace_mean=float(np.mean(shrinktraces)),
                ridge_system_condition_max=max(condition),support_effective_mean=float((1/weights.square().sum(1)).mean()),
                constant_seconds=constant_seconds,local_block_seconds=local_seconds,elapsed_seconds=time.perf_counter()-fold_start,
                estimated_fullFIT_response_seconds=local_seconds*len(ids)/64,
                fixed_FIT_memory_and_keycache_unchanged=True,model_checkpoint_data_bytes_unchanged=True,
                RNG_unchanged=True,baseparameter_unchanged=True,optimizer_updates=0,query_labels_read=False,
                owninner_score_computed=False,finite_FIT_block_only=True,
                query_key_source='frozen canonical cache first64, byteexact actualrows; not original batch64 FIT-metric encode')
            report['folds'].append(row);save(out,report);save(alias,report)
        peer=root/'audit_data_binding/ROOT_DATA_BINDING_GATE.json'
        require(peer.exists(),'Independent constant data binding gate exists')
        peer_report=json.loads(peer.read_text(encoding='utf-8'))
        require(peer_report.get('passed',peer_report.get('status')=='passed'),'Independentconstant gate passed')
        report['independent_constant_data_binding_gate']=dict(path=str(peer),sha256=sha(peer))
        require(all(sha(root/name)==h for name,h in local_sources.items()),'Final response/testsource unchanged')
        report.update(status='passed',passed=True,elapsed_seconds=time.perf_counter()-started,
            source_bytes_unchanged=True,all_bound_models_data_source_unchanged=True,
            production_freeze_or_launch_authorized_by_this_gate=False,
            interpretation='Engineering equations and role boundaries passed only. Signed local weights can extrapolate; no validation benefit or new candidate inferred.')
        save(out,report);save(alias,report)
        print(json.dumps(dict(passed=True,gate=str(out),gate_sha256=sha(out),folds=[{k:r[k] for k in ('fold','FIT_rows','local_block_seconds','stationarity','signed_weight_negative_mass_mean','signed_weight_L1_max','displacement_norm_mean','ridge_shrink_trace_mean')} for r in report['folds']],elapsed_seconds=report['elapsed_seconds']),ensure_ascii=False))
        return 0
    except Exception:
        report.update(status='failed',passed=False,elapsed_seconds=time.perf_counter()-started,traceback=traceback.format_exc(),model_negative_evidence=False)
        save(out,report);save(alias,report);save(root/'ACTUAL_FIT_GATE_FAILED.json',report)
        print(report['traceback']);return 1

if __name__=='__main__':raise SystemExit(main())
