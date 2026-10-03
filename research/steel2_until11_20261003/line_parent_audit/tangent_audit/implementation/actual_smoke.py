"""Bounded engineering only; outer target values are never decoded/scored.

Only worker_template.learning_calls is called; worker_template.run is forbidden.
Main/solver/stage-loader sources are immutable and checked against root review.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import ctypes,hashlib,json,pathlib,subprocess,time,traceback,zipfile

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ANCHOR_ATOL=1e-3 # inherited actual B10 test_full19 engineering contract
COLD_ATOL=1e-8

def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=pathlib.Path(path).resolve()
    if HERE not in path.parents:raise ValueError('write outside own implementation')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def memory():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),
          ('available',ctypes.c_ulonglong),('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),
          ('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    status=Status();status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise OSError('memory query failed')
    return float(status.available/2**30)

def assert_reviewed_sources():
    report=json.loads((HERE/'ENGINEERING_REPORT.json').read_text(encoding='utf-8-sig'))
    files=('parent_tangent.py','lad_map.py','stage_binding.py')
    for name in files:
        if sha(HERE/name)!=report['source_sha256'][name]:raise ValueError('root-reviewed source changed: '+name)
    return {name:sha(HERE/name) for name in (*files,'actual_smoke.py','worker_template.py','model_common.py')}

def run():
    reviewed=assert_reviewed_sources()
    gate=json.loads((HERE/'REAL_RESOURCE_GATE.json').read_text(encoding='utf-8-sig'))
    if gate['available_ram_gib']<5.9 or gate['logical_cores']<4:
        save(HERE/'ACTUAL_BENCHMARK.json',dict(status='DEFERRED_RESOURCE',gate=gate));return
    import numpy as np,torch
    import parent_tangent as pt
    import worker_template as worker
    torch.set_num_threads(1)
    job=json.loads((ROOT/'jobs/FULL_G0_FrozenW07_dev0.json').read_text(encoding='utf-8-sig'))
    dataset=ROOT/'data/dataset.npz';parent=ROOT/'data/parents_w07/dev0/predictions.npz'
    if sha(dataset)!=job['dataset_sha256'] or sha(parent)!=job['parent_prediction_sha256']:
        raise ValueError('dataset/parent hash mismatch')
    if sha(ROOT/'data/protocol.json')!=job['protocol_sha256']:
        raise ValueError('protocol hash mismatch')
    with np.load(parent,allow_pickle=False) as archive:
        indices={k:archive[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        # Parent Time is used solely for engineering equality; never fit input.
        expected=archive['selection_valid_pred'].copy()
        expected_outer=archive['valid_pred'].copy()
    a,b,tr,va=(indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'))
    if set(tr)&set(va) or set(a)&set(b) or set(np.r_[a,b])!=set(tr):raise ValueError('partition overlap')
    with np.load(dataset,allow_pickle=False) as archive:
        x=archive['X'].astype(float);names=archive['names'].tolist()
    stats=dict(min_available_ram_gib=memory(),start_available_ram_gib=memory())
    phase_start=time.monotonic()
    def reserve():
        available=memory();stats['min_available_ram_gib']=min(stats['min_available_ram_gib'],available)
        if available<5.:raise RuntimeError('DEFERRED_RESOURCE: remaining RAM below5GiB')
        if time.monotonic()-phase_start>900:raise TimeoutError('bounded engineering phase exceeded15minutes')
    pt.verify_loader_binding()
    cfg=dict(arm='body',fit_idx=a.tolist(),query_idx=b.tolist())
    binding,ck,sources,coefs=pt.load_stage(cfg,x[a],x[b],names)
    binding={**binding,'entries':[{**e,'serialized_source_sha256':hashlib.sha256(s.encode()).hexdigest()}
         for e,s in zip(binding['entries'],sources)]}
    report=dict(status='STARTED',no_query_labels_read=True,no_outer_labels_read=True,source_sha256=reviewed,
        dataset_sha256=sha(dataset),parent_prediction_sha256=sha(parent),gate=gate,
        binding_identity=binding['identity'],fit_rows=len(a),query_rows=len(b),rank32=True,
        original_checkpoint_hashes=[dict(path=e['path'],sha256=e['sha256'],source=e['source'],source_sha256=e['source_sha256']) for e in binding['entries']],
        baseline_dependencies=binding['source_sha256'],baseline_fit_metadata_sha256=binding['fit_metadata_sha256'],arms={})
    if '--resume-worker' in sys.argv:
        previous=json.loads((HERE/'ACTUAL_BENCHMARK_INITIAL.json').read_text(encoding='utf-8-sig'))
        if previous['status']!='PASS' or previous['dataset_sha256']!=sha(dataset):
            raise ValueError('cannot resume failed/changed benchmark')
        for name in ('parent_tangent.py','lad_map.py','stage_binding.py'):
            if previous['source_sha256'][name]!=reviewed[name]:raise ValueError('benchmark model source changed')
        report['arms']=previous['arms']
        report['initial_benchmark_report_sha256']=sha(HERE/'ACTUAL_BENCHMARK_INITIAL.json')
        report['benchmark_repeated']=False
        report['resumed_worker_after_storage_reader_layout_repair']=True
    save(HERE/'ACTUAL_BENCHMARK.json',report)
    model=pt.ParentTangentModel(dict(arm='body'),names,binding,ck,sources,coefs)
    zero=np.column_stack(model.anchor(x[b]))
    diff=np.abs(zero-expected)
    report['anchor_replay']=dict(max_abs_by_target=diff.max(0).tolist(),bitwise_equal=bool(np.array_equal(zero,expected)),
        strict_allclose_1e_8=bool(np.allclose(zero,expected,rtol=0,atol=1e-8)),engineering_atol=ANCHOR_ATOL,
        engineering_compatible=bool(np.allclose(zero,expected,rtol=0,atol=ANCHOR_ATOL)),parent_used_only_for_comparison=True)
    save(HERE/'ACTUAL_BENCHMARK.json',report)
    if not report['anchor_replay']['engineering_compatible']:raise ValueError('actual anchor mismatch')
    params=[]
    for j,e in enumerate(model.experts):
        params.append(dict(member=model.member_ordinals[j],total=sum(p.numel() for p in e.parameters()),
            body=sum(p.numel() for n,p in e.named_parameters() if n.startswith('backbone.')),
            head=sum(p.numel() for n,p in e.named_parameters() if n.startswith('median_head.'))))
    report['parameter_counts']=params
    for arm in (() if '--resume-worker' in sys.argv else ('body','head')):
        model.config['arm']=arm
        tick=time.monotonic();features=model.raw_features(x[a[:64]],callback=reserve);seconds=time.monotonic()-tick
        estimate=2.5*seconds*(len(a)+len(b)+len(tr)+len(va))/64+120.
        report['arms'][arm]=dict(seconds_all19_rank32_first64_fit=seconds,shape=list(features.shape),
            feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),finite=bool(np.isfinite(features).all()),
            rms_range=[float(np.sqrt(np.mean(features**2,axis=0)).min()),float(np.sqrt(np.mean(features**2,axis=0)).max())],
            extrapolated_complete_two_stage_seconds_with_2_5x_and120s_allowance=estimate,
            within_15minutes=estimate<900.)
        save(HERE/'ACTUAL_BENCHMARK.json',report)
        print(json.dumps(dict(phase='benchmark',arm=arm,seconds=seconds,extrapolated_seconds=estimate)),flush=True)
    report['status']='PASS' if all(r['within_15minutes'] for r in report['arms'].values()) else 'DEFERRED_RUNTIME_BOUND'
    report['resources']=stats.copy();save(HERE/'ACTUAL_BENCHMARK.json',report)
    if report['status']!='PASS':return
    del model,ck,sources

    # Selectively decode ONLY authorized training target rows from the NPZ
    # member. ZIP may internally decompress skipped bytes, but no outer target
    # values are materialized, indexed, passed, saved or evaluated.
    y=np.full((len(x),2),np.nan,dtype=float)
    with zipfile.ZipFile(dataset) as archive,archive.open('y.npy') as stream:
        version=np.lib.format.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else:raise ValueError('unsupported target member version')
        if shape!=(len(x),2) or dtype.hasobject:raise ValueError('unexpected target layout')
        offset=stream.tell();row_bytes=2*dtype.itemsize
        if fortran:
            for column in range(2):
                for index in sorted(tr.tolist()):
                    stream.seek(offset+(column*len(x)+index)*dtype.itemsize)
                    y[index,column]=np.frombuffer(stream.read(dtype.itemsize),dtype=dtype,count=1)[0]
        else:
            for index in sorted(tr.tolist()):
                stream.seek(offset+index*row_bytes)
                y[index]=np.frombuffer(stream.read(row_bytes),dtype=dtype,count=2)
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('target scope guard')
    # Original learning_calls remains byte-identical; its parent tuple is None.
    parents={k:None for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    warm={stage:dict(fit_idx=fit.tolist(),query_idx=query.tolist(),entries=[])
        for stage,fit,query in [('selection',a,b),('refit',tr,va)]}
    smoke=dict(status='STARTED',outer_y_values_decoded=False,outer_y_argument_is_nan=True,
        parent_Time_passed_to_learning_calls=False,original_learning_calls_used=True,
        root_reviewed_sources_unchanged=True,query_labels_internal_selection_only=True,arms={})
    smoke['target_storage_layout']='Fortran' if fortran else 'C'
    smoke['target_rows_decoded']=sorted(tr.tolist())
    save(HERE/'WORKER_SMOKE.json',smoke)
    np.save(HERE/'actual_outer_query_X.npy',x[va])

    def cold_check(model,prediction,inputs,directory,tag):
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(tag+'.pt');model.save(path)
        loaded=pt.ParentTangentModel.load(path);same=loaded.predict(inputs)
        np.save(directory/(tag+'_X.npy'),inputs)
        proc=subprocess.run([sys.executable,str(HERE/'actual_smoke.py'),'--cold',str(path),str(directory/(tag+'_X.npy')),str(directory/(tag+'_cold.npy'))],
            cwd=HERE,env=os.environ.copy(),capture_output=True,text=True,timeout=900)
        (directory/(tag+'_cold_stdout.txt')).write_text(proc.stdout,encoding='utf-8')
        (directory/(tag+'_cold_stderr.txt')).write_text(proc.stderr,encoding='utf-8')
        if proc.returncode:raise RuntimeError('cold process failed: '+proc.stderr)
        cold=np.load(directory/(tag+'_cold.npy'))
        result=dict(model_path=str(path),model_sha256=sha(path),same_process_bitwise=bool(np.array_equal(prediction,same)),
            same_process_max_abs=float(np.abs(prediction-same).max()),fresh_process_bitwise=bool(np.array_equal(prediction,cold)),
            fresh_process_max_abs=float(np.abs(prediction-cold).max()),numerical_atol=COLD_ATOL,
            numerical_pass=bool(np.allclose(prediction,same,rtol=0,atol=COLD_ATOL) and np.allclose(prediction,cold,rtol=0,atol=COLD_ATOL)),
            serialized_baseline_binding=model.binding,baseline_external_canonical_dependency=True,
            cold_input_contains_X_only=True,no_outer_target_read=True)
        save(directory/(tag+'_COLD_REPORT.json'),result)
        if not result['numerical_pass']:raise ValueError('cold-load mismatch')
        return result

    for arm in ('body','head'):
        phase_start=time.monotonic();tick=phase_start
        selected,final=worker.learning_calls(pt,dict(arm=arm),x,y,parents,names,indices,261003,warm,callback=reserve)
        output=HERE/'actual_smoke'/arm
        final_zero=np.column_stack(final['model'].anchor(x[va]))
        zero_delta=np.max(np.abs(final_zero-expected_outer),axis=0)
        if not np.allclose(final_zero,expected_outer,rtol=0,atol=ANCHOR_ATOL):raise ValueError('refit zero mismatch')
        unchanged_iron=bool(np.array_equal(final['prediction'][:,0],final_zero[:,0]))
        if not unchanged_iron:raise ValueError('Iron changed')
        cold=cold_check(final['model'],final['prediction'],x[va],output,'selected_refit')
        def risk(stage,fit):
            pred=stage['train_prediction'];truth=y[fit]
            return dict(fit_Time_MAE=float(np.mean(np.abs(truth[:,1]-pred[:,1]))),
                fit_Time_WMAPE=float(np.sum(np.abs(truth[:,1]-pred[:,1]))/np.sum(truth[:,1])),
                fit_Iron_MAE=float(np.mean(np.abs(truth[:,0]-pred[:,0]))))
        curves=dict(selection=selected['curves'],refit=final['curves'],selection_fit=risk(selected,a),refit_fit=risk(final,tr),
            INTERNAL_zero_vs_solution_MAE=selected['diagnostics']['selection_comparison'],
            selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],
            outer_target_read_or_scored=False)
        save(output/'curves.json',curves)
        smoke['arms'][arm]=dict(status='ENGINEERING_PASS_NOT_BENEFIT',seconds=time.monotonic()-tick,
            accepted_stage=selected['selected_settings']['stage'],selected_settings=selected['selected_settings'],
            curves_path=str(output/'curves.json'),selection_solver_certificate=selected['diagnostics']['solver_certificate'],
            refit_solver_certificate=final['diagnostics']['solver_certificate'],refit_zero_delta_vs_stored_W07=zero_delta.tolist(),
            refit_zero_comparison_atol=ANCHOR_ATOL,unchanged_Iron_bitwise=unchanged_iron,cold_load=cold,
            beta_l2=float(np.linalg.norm(final['model'].beta)))
        save(HERE/'WORKER_SMOKE.json',smoke)
        print(json.dumps(dict(phase='worker_smoke',arm=arm,accepted_stage=selected['selected_settings']['stage'],seconds=smoke['arms'][arm]['seconds'])),flush=True)
    if all(row['accepted_stage']==0 for row in smoke['arms'].values()):
        phase_start=time.monotonic()
        cfg=dict(arm='body',fit_idx=a.tolist(),query_idx=b.tolist())
        forced=pt.fit_predict(cfg,x[a],y[a],None,x[b],None,names,261003,
            selected_settings=dict(arm='body',stage=1,rank=32,direction_seed=261003,lambda_l2=.003),callback=reserve)
        # Converged fit-only model serialization uses FIT X, no query labels.
        cold=cold_check(forced['model'],forced['train_prediction'],x[a],HERE/'actual_smoke/nonzero_fit_only','converged_body_fit_only')
        smoke['additional_nonzero_fit_only']=dict(arm='body',no_query_labels_read=True,outer_scoring=False,
            solver_certificate=forced['diagnostics']['solver_certificate'],fit_risk=risk(forced,a),
            beta_l2=float(np.linalg.norm(forced['model'].beta)),cold_load=cold)
    smoke['resources']=stats;smoke['status']='ENGINEERING_PASS_PENDING_ROOT_REVIEW_NO_FORMAL_FREEZE'
    save(HERE/'WORKER_SMOKE.json',smoke)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':
        import numpy as np,torch
        import parent_tangent as pt
        torch.set_num_threads(1)
        model=pt.ParentTangentModel.load(sys.argv[2]);inputs=np.load(sys.argv[3])
        np.save(sys.argv[4],model.predict(inputs))
    else:
        try:run()
        except Exception as exc:
            report=dict(status='FAIL_CLOSED',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),
                no_outer_target_scoring=True,main_sources_unchanged=True)
            if hasattr(exc,'certificate'):report['solver_certificate']=exc.certificate
            save(HERE/'ACTUAL_ENGINEERING_ERROR.json',report)
            print(json.dumps(report),flush=True);sys.exit(1)
