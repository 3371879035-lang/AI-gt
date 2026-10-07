"""Once bounded actual engineering; never calls worker.run or reads outer y."""
import os,sys
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,traceback,zipfile
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'line_parent_audit/honest_information/teacher_world'
EXPECTED_MAIN='66d0393d0c2529ee7fc3f1d3ee207b46f3f3ad5fcad6780bd1c737354537c7bd'

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def save(p,value):
    p=pathlib.Path(p).resolve()
    if HERE not in p.parents:raise ValueError('output outside own honest_world')
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def memory():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),
            ('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    state=Status();state.length=ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):raise OSError('memory query')
    return state.available/2**30
def comparison(a,b):
    import numpy as np
    diff=np.abs(a-b)
    return dict(bitwise_equal=bool(np.array_equal(a,b)),max_abs_by_target=diff.max(0).tolist(),
        strict_allclose_1e_8=bool(np.allclose(a,b,rtol=0,atol=1e-8)),inherited_engineering_atol=1e-3,
        engineering_compatible=bool(np.allclose(a,b,rtol=0,atol=1e-3)))

def materialize_train_y(dataset,x,tr,va):
    """Exact unchanged selective Fortran/C reader block from prior helper."""
    import numpy as np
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
    return y

def run():
    review_path=ROOT/'reviews/HONEST_WORLD_TANGENT_SOURCE_ROOT_REVIEW.json';review=read(review_path)
    for name,digest in review['source_files'].items():
        if sha(HERE/name)!=digest:raise ValueError('root reviewed source changed '+name)
    if sha(HERE/'honest_world.py')!=EXPECTED_MAIN:raise ValueError('main hash mismatch')
    if sha(HERE/'worker_template.py')!=sha(HERE.parent/'implementation/worker_template.py'):raise ValueError('original worker copy mismatch')
    gate=read(HERE/'ACTUAL_RESOURCE_GATE.json')
    if gate['available_ram_gib']<5.9 or gate['logical_cores']<4:
        save(HERE/'ACTUAL_SUMMARY.json',dict(status='DEFERRED_RESOURCE',gate=gate));return
    import numpy as np,torch
    import honest_world as hw
    import worker_template as worker
    torch.set_num_threads(1)
    job=read(ROOT/'jobs/FULL_G0_FrozenW07_dev0.json')
    dataset=ROOT/'data/dataset.npz';parent=ROOT/'data/parents_w07/dev0/predictions.npz'
    if sha(dataset)!=job['dataset_sha256'] or sha(parent)!=job['parent_prediction_sha256'] or sha(ROOT/'data/protocol.json')!=job['protocol_sha256']:
        raise ValueError('actual input checksum')
    with np.load(dataset,allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    with np.load(parent,allow_pickle=False) as z:
        indices={key:z[key].astype(int) for key in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
    a,b,tr,va=(indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'))
    if len(tr)!=1376 or len(a)!=1100 or len(b)!=276 or len(va)!=689:raise ValueError('approved partition sizes')
    y=materialize_train_y(dataset,x,tr,va)
    parents={k:None for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    warm={stage:dict(fit_idx=fit.tolist(),query_idx=query.tolist(),entries=[])
        for stage,fit,query in [('selection',a,b),('refit',tr,va)]}
    stats=dict(start_available_gib=memory(),min_available_gib=memory())
    phase_start=time.monotonic()
    def reserve():
        free=memory();stats['min_available_gib']=min(stats['min_available_gib'],free)
        if free<5.:raise RuntimeError('DEFERRED_RESOURCE remainingRAM<5GiB')
        if time.monotonic()-phase_start>900:raise TimeoutError('bounded phase15minute limit')
    output=dict(status='STARTED',source_review_path=str(review_path),source_review_sha256=sha(review_path),
        main_sha256=sha(HERE/'honest_world.py'),actual_helper_sha256=sha(__file__),original_worker_sha256=sha(HERE/'worker_template.py'),
        dataset_sha256=sha(dataset),parent_indices_sha256=sha(parent),outer_targets_decoded=False,outer_y_is_nan=True,
        parent_Time_supplied=False,worker_run_called=False,rank32_fullarrays=True,arms={},resources=stats)
    save(HERE/'ACTUAL_SUMMARY.json',output)

    def cold_check(model,pred,inputs,directory,tag):
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(tag+'.pt');model.save(path)
        same=hw.HonestWorldModel.load(path).predict(inputs)
        xp=directory/(tag+'_X.npy');np.save(xp,inputs)
        proc=subprocess.run([sys.executable,__file__,'--cold',str(path),str(xp),str(directory/(tag+'_cold.npy'))],
            cwd=HERE,env=os.environ.copy(),capture_output=True,text=True,timeout=900)
        (directory/(tag+'_stdout.txt')).write_text(proc.stdout,encoding='utf-8')
        (directory/(tag+'_stderr.txt')).write_text(proc.stderr,encoding='utf-8')
        if proc.returncode:raise RuntimeError('fresh cold failed '+proc.stderr)
        cold=np.load(directory/(tag+'_cold.npy'))
        report=dict(model_path=str(path),model_sha256=sha(path),same_process=comparison(pred,same),fresh_process=comparison(pred,cold),
            inputs_X_only=True,outer_targets_read=False,world_count=len(model.worlds),world_state=[dict(
                world=w.binding['world_ordinal'],identity=w.binding['identity'],teacher_hash=w.binding['teacher_fit_hash'],
                held_calibration_hash=w.binding['correction_calibration_hash'],mean_Time=w.mean_time,
                rms_sha256=hashlib.sha256(w.rms.tobytes()).hexdigest(),beta_sha256=hashlib.sha256(w.beta.tobytes()).hexdigest(),
                beta_l2=float(np.linalg.norm(w.beta)),source_sha256=[e['source_sha256'] for e in w.binding['entries']],
                checkpoint_sha256=[e['sha256'] for e in w.binding['entries']],baseline_binding=w.binding['verified_provenance']) for w in model.worlds])
        save(directory/(tag+'_COLD_REPORT.json'),report)
        if not report['same_process']['strict_allclose_1e_8'] or not report['fresh_process']['strict_allclose_1e_8']:
            raise ValueError('cold numerical mismatch')
        return report

    # Source-bound original B12 graph only. No old fitting or target access.
    sys.path.insert(1,str(OLD))
    spec=importlib.util.spec_from_file_location('_original_B12_world_graph',OLD/'world_decoder.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    reference_job=read(ROOT/'results/WORLD_I0_FrozenTeacherCommittee_dev0.json')
    if sha(reference_job['model_path'])!=reference_job['model_sha256']:raise ValueError('original B12 saved model checksum')
    stored_pred=ROOT/'artifacts/WORLD_I0_FrozenTeacherCommittee_dev0/predictions.npz'
    if sha(stored_pred)!=reference_job['prediction_sha256']:raise ValueError('original B12 output checksum')
    with np.load(stored_pred,allow_pickle=False) as z:stored_outer=z['pred'].copy() # NEVER z['truth']

    def original_zero_graph(stage,fit_idx,query_idx):
        cfg=dict(arm='body',fit_idx=fit_idx.tolist(),query_idx=query_idx.tolist())
        binding,ck,sources,coefs=hw.pt.load_stage(cfg,x[fit_idx],x[query_idx],names)
        binding={**binding,'_current_fit':fit_idx.tolist(),'_current_query':query_idx.tolist()}
        zero=old.World(dict(arm='frozen_world'),names,binding,ck,sources,coefs,np.zeros(41),np.ones(41)).predict(x[query_idx])
        return zero
    original_selection=original_zero_graph('selection',a,b)
    original_refit=old.World.load(reference_job['model_path']).predict(x[va])
    old_stored=comparison(original_refit,stored_outer)
    if not old_stored['engineering_compatible']:raise ValueError('original B12 graph-versus-stored refit mismatch')
    output['original_B12_graph_vs_stored_refit']=old_stored
    output['original_B12_only_predictions_read']=True
    save(HERE/'ACTUAL_SUMMARY.json',output)

    def fit_risk(result,rows):
        pred=result['train_prediction'];truth=y[rows]
        return dict(Time_MAE=float(np.mean(np.abs(truth[:,1]-pred[:,1]))),Time_WMAPE=float(np.sum(np.abs(truth[:,1]-pred[:,1]))/np.sum(truth[:,1])))

    for arm in ('zero_world','head','body'):
        phase_start=time.monotonic();tick=phase_start
        selected,final=worker.learning_calls(hw,dict(arm=arm),x,y,parents,names,indices,261003,warm,callback=reserve)
        selection_zero=selected['model'].zero_prediction(x[b]);refit_zero=final['model'].zero_prediction(x[va])
        stage_compare=dict(selection_vs_original_B12_graph=comparison(selection_zero,original_selection),
            refit_vs_original_B12_saved_model=comparison(refit_zero,original_refit),
            refit_vs_original_B12_stored_predictions=comparison(refit_zero,stored_outer))
        if not all(row['engineering_compatible'] for row in stage_compare.values()):raise ValueError('zero committee replay mismatch')
        iron_unchanged=bool(np.array_equal(final['prediction'][:,0],refit_zero[:,0]))
        if not iron_unchanged:raise ValueError('original Iron changed')
        directory=HERE/'actual'/arm
        cold=cold_check(final['model'],final['prediction'],x[va],directory,'selected_refit')
        curves=dict(selection=selected['curves'],refit=final['curves'],selection_diagnostics=selected['diagnostics'],
            refit_diagnostics=final['diagnostics'],selected_fit_risk=fit_risk(selected,a),refit_fit_risk=fit_risk(final,tr),
            selected_settings=selected['selected_settings'],outer_targets_scored=False)
        save(directory/'curves.json',curves)
        independent=(len({id(w.beta) for w in final['model'].worlds})==3 and len({id(w.rms) for w in final['model'].worlds})==3)
        if not independent:raise ValueError('world fitted state shared')
        row=dict(status='ENGINEERING_PASS_NOT_GAIN',seconds=time.monotonic()-tick,accepted_stage=selected['selected_settings']['stage'],
            internal_comparison=selected['diagnostics']['selection_comparison'],zero_replay=stage_compare,unchanged_Iron_bitwise=iron_unchanged,
            independent_world_states=independent,world_count=3,selection_curves=selected['curves'],refit_curves=final['curves'],
            selected_fit_risk=curves['selected_fit_risk'],refit_fit_risk=curves['refit_fit_risk'],cold=cold,
            curves_path=str(directory/'curves.json'),curves_sha256=sha(directory/'curves.json'),
            verified_teacher_checkpoints_each_stage=57,actual_seed_recipe_teacher_preprocessing_loader_pass=True)
        output['arms'][arm]=row;output['resources']=stats.copy();save(HERE/'ACTUAL_SUMMARY.json',output)
        print(json.dumps(dict(arm=arm,phase='complete_selection_refit_and_cold',stage=row['accepted_stage'],seconds=row['seconds'],internal=row['internal_comparison'])),flush=True)

    if all(output['arms'][arm]['accepted_stage']==0 for arm in ('head','body')):
        phase_start=time.monotonic()
        forced=hw.fit_predict(dict(arm='body',fit_idx=a.tolist(),query_idx=b.tolist()),x[a],y[a],None,x[b],None,names,261003,
            selected_settings=dict(arm='body',stage=1,rank=32,direction_seed=261003,lambda_l2=.003),callback=reserve)
        directory=HERE/'actual/nonzero_fit_only'
        cold=cold_check(forced['model'],forced['train_prediction'],x[a],directory,'all3_converged_BODY_fit_only')
        output['additional_fit_only_BODY']=dict(status='NONZERO_SERVING_ENGINEERING_ONLY',selection_or_outer_scoring=False,
            curves=forced['curves'],fit_risk=fit_risk(forced,a),cold=cold)
    if sha(HERE/'honest_world.py')!=EXPECTED_MAIN:raise ValueError('science source changed during run')
    output['resources']=stats;output['status']='ACTUAL_ENGINEERING_PASS_PENDING_ROOT_REVIEW_NO_FORMAL_FREEZE'
    output['actual_benefit']='NOT_ESTABLISHED';save(HERE/'ACTUAL_SUMMARY.json',output)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':
        import numpy as np,torch
        import honest_world as hw
        torch.set_num_threads(1)
        model=hw.HonestWorldModel.load(sys.argv[2]);np.save(sys.argv[4],model.predict(np.load(sys.argv[3])))
    else:
        try:run()
        except Exception as exc:
            error=dict(status='FAIL_CLOSED_INVALID_ENGINEERING_EVIDENCE',error_type=type(exc).__name__,error=str(exc),
                traceback=traceback.format_exc(),outer_targets_scored=False,main_sha256=sha(HERE/'honest_world.py'))
            if hasattr(exc,'certificate'):error['solver_certificate']=exc.certificate
            save(HERE/'ACTUAL_ERROR.json',error);print(json.dumps(error),flush=True);sys.exit(1)
