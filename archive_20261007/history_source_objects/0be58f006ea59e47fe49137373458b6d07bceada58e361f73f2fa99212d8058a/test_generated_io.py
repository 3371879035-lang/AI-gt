"""Generated in-RAM NPY payload/identity contracts; no official inputs opened."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import ast,ctypes,hashlib,importlib.util,io,json,pathlib,time,zipfile
H=pathlib.Path(__file__).resolve().parent


def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m


class Tracking(io.BytesIO):
    def __init__(self,value):super().__init__(value);self.reads=[]
    def read(self,count=-1):
        start=self.tell();raw=super().read(count);self.reads.append((start,start+len(raw)));return raw


def main():
    start=time.monotonic();admission=free()
    if admission<5.9:raise MemoryError('Generated IO admission5.9GiB')
    import psutil
    cpu_admission=psutil.cpu_percent(interval=.15)*psutil.cpu_count(logical=True)/100
    if cpu_admission+1>20:raise RuntimeError('Generated IO measured CPU admissioncap20')
    import numpy as np
    from threadpoolctl import threadpool_info
    native=threadpool_info()
    if any(v.get('num_threads')!=1 for v in native):raise RuntimeError('Generated native1 measurement')
    boundary=load(H/'io_boundary.py','_generated_boundary');diagnostic=load(H.parent/'source.py','_generated_diagnostic')
    checks=[];payload_proofs=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,fn):
        try:fn()
        except ValueError:checks.append(name);return
        raise AssertionError(name)
    tr=(0,2,4,5,7,8);forbidden=(1,3,6)
    for fortran in (False,True):
        for version in ((1,0),(2,0)):
            y=np.full((9,2),np.nan,dtype='>f8')
            for i in tr:y[i]=[100.+i,50.+i]
            if fortran:y=np.asfortranarray(y)
            buf=io.BytesIO();np.lib.format.write_array(buf,y,version=version,allow_pickle=False)
            stream=Tracking(buf.getvalue());out,proof=boundary.selective_targets(np,stream,9,tr)
            payload_reads=[(a,b) for a,b in stream.reads if a>=proof['payload_offset']]
            requested=[(a,b) for a,b,_,_ in proof['requested_payload_intervals']]
            tag=('F' if fortran else 'C')+'_'+str(version[0])
            check(tag+'_read_intervals_exact',payload_reads==requested)
            check(tag+'_selected_targets_only',np.array_equal(out[list(tr)],y[list(tr)]))
            check(tag+'_forbidden_targets_stay_nan',np.isnan(out[list(forbidden)]).all())
            check(tag+'_decoded_value_count',proof['decoded_target_values']==12 and proof['forbidden_rows_decoded']==0)
            # Exact interval union cannot intersect forbidden scalar positions.
            width=8;offset=proof['payload_offset']; forbidden_positions=[]
            for row in forbidden:
                for col in (0,1):
                    pos=offset+(col*9+row)*width if fortran else offset+(row*2+col)*width
                    forbidden_positions.append((pos,pos+width))
            check(tag+'_no_forbidden_payload_interval',all(not (a<d and c<b) for a,b in requested for c,d in forbidden_positions))
            payload_proofs.append(dict(layout=tag,header_end=offset,requested_reads=len(requested),
                decoded_payload_bytes=sum(b-a for a,b in requested),forbidden_payload_intersections=0,
                proof='Tracking BytesIO read intervals after NPY header equal selected scalar/row intervals exactly'))
            zipped=io.BytesIO()
            with zipfile.ZipFile(zipped,'w',compression=zipfile.ZIP_DEFLATED) as archive:archive.writestr('y.npy',buf.getvalue())
            with zipfile.ZipFile(io.BytesIO(zipped.getvalue())) as archive:
                with archive.open('y.npy') as target_stream:zout,zproof=boundary.selective_targets(np,target_stream,9,tr)
            check(tag+'_compressed_ZIP_selective_decode',np.array_equal(zout[list(tr)],y[list(tr)]) and np.isnan(zout[list(forbidden)]).all() and zproof['decoded_target_values']==12)
    buf=io.BytesIO();np.lib.format.write_array(buf,np.ones((9,2)),allow_pickle=False);raw=buf.getvalue()
    reject('duplicate_allowed_row_rejected',lambda:boundary.selective_targets(np,io.BytesIO(raw),9,(0,0)))
    reject('out_of_range_row_rejected',lambda:boundary.selective_targets(np,io.BytesIO(raw),9,(9,)))
    reject('wrong_nrows_rejected',lambda:boundary.selective_targets(np,io.BytesIO(raw),8,(0,)))
    reject('truncated_selected_payload_rejected',lambda:boundary.selective_targets(np,io.BytesIO(raw[:-8]),9,(8,)))
    bad=io.BytesIO();np.lib.format.write_array(bad,np.ones((9,2),dtype=np.int64),allow_pickle=False)
    reject('integer_target_dtype_rejected',lambda:boundary.selective_targets(np,io.BytesIO(bad.getvalue()),9,(0,)))
    a,b,alltr=tuple(range(6)),tuple(range(6,9)),tuple(range(9));va=(9,10)
    indices={k:np.array(v) for k,v in zip(('selection_train_idx','selection_valid_idx','train_idx','valid_idx'),(a,b,alltr,va))}
    check('legal_partition',boundary.checked_partitions(np,indices,11)==(list(a),list(b),list(alltr),list(va)))
    wrong={**indices,'train_idx':np.array(alltr,dtype=float)}
    reject('float_index_rejected_before_cast',lambda:boundary.checked_partitions(np,wrong,11))
    wrong={**indices,'valid_idx':np.array((8,10))}
    reject('outer_overlap_rejected',lambda:boundary.checked_partitions(np,wrong,11))
    h='a'*64;traces=[]
    for stage,q,fit in [('selection_train_oof/inner0',(0,1),(2,3,4,5)),
                       ('selection_train_oof/inner1',(2,3),(0,1,4,5)),
                       ('selection_train_oof/inner2',(4,5),(0,1,2,3)),
                       ('selection_valid',(8,6,7),a),
                       ('outer_train_oof/inner0',(0,3,6),(1,2,4,5,7,8)),
                       ('outer_train_oof/inner1',(1,4,7),(0,2,3,5,6,8)),
                       ('outer_train_oof/inner2',(2,5,8),(0,1,3,4,6,7))]:
        traces.append(dict(stage=stage,eval_idx=list(q),fit_idx=list(fit),
             detail=dict(calibration_fit_idx=list(fit),parent_recipe_hash=h,full_data_calibration_used=False,
                         identity='generated_'+stage,prediction_sha256='b'*64)))
    metadata=dict(parent_recipe_hash=h,full_training_weights_used=False,fit_trace=traces)
    parents={k:np.array([[100.+i,50.+i] for i in ids]) for k,ids in
             (('selection_train_oof',a),('selection_valid_pred',b),('train_oof',alltr))}
    worlds,private=boundary.build_worlds(np,diagnostic,indices,parents,metadata)
    check('query_trace_order_aligns_by_identity',worlds[1].blocks[0].query_ids==(8,6,7) and worlds[1].blocks[0].time_predictions==(58.,56.,57.))
    check('all_seven_top_parent_blocks',len(private)==7)
    y={i:50.+i for i in alltr}
    report=diagnostic.diagnose(a_ids=a,b_ids=b,tr_ids=alltr,y_a={i:y[i] for i in a},y_b={i:y[i] for i in b},y_tr=y,
        selection_train_oof=worlds[0],selection_valid_full_a=worlds[1],train_oof=worlds[2],
        feature_groups={i:'0x1.0p+0' for i in alltr},grouping_declaration='Generated literal nominal category')
    check('source_accepts_generated_bound_worlds',report['status']=='DESCRIPTIVE_CALLER_SUPPLIED_ONLY')
    rendered=json.dumps(report)
    check('aggregate_no_raw_id_or_parent_arrays',all(v not in rendered for v in ('query_ids','fit_ids','time_predictions','requested_payload_intervals')))
    import copy
    bad=copy.deepcopy(metadata);bad['fit_trace'][3]['detail']['calibration_fit_idx']=list(reversed(a))
    reject('ordered_calibration_mismatch_rejected',lambda:boundary.build_worlds(np,diagnostic,indices,parents,bad))
    bad=copy.deepcopy(metadata);bad['fit_trace'].append(copy.deepcopy(bad['fit_trace'][3]))
    reject('duplicate_top_stage_rejected',lambda:boundary.build_worlds(np,diagnostic,indices,parents,bad))
    bad=copy.deepcopy(metadata);bad['fit_trace'][3]['detail']['parent_recipe_hash']='c'*64
    reject('recipe_mismatch_rejected',lambda:boundary.build_worlds(np,diagnostic,indices,parents,bad))
    bad=copy.deepcopy(metadata);bad['fit_trace'][3]['detail']['full_data_calibration_used']=True
    reject('full_data_calibration_rejected',lambda:boundary.build_worlds(np,diagnostic,indices,parents,bad))
    helper=load(H/'run.py','_generated_helper_import_only')
    class MissingGate:
        def __truediv__(self,name):return self
        def exists(self):return False
    saved_h=helper.H;helper.H=MissingGate()
    try:reject('missing_root_gate_rejected_before_input_IO',helper.gate)
    finally:helper.H=saved_h
    tree=ast.parse((H/'run.py').read_text('utf-8'))
    check('helper_no_torch_or_checkpoint_loader',not any(isinstance(v,(ast.Import,ast.ImportFrom)) and
        (any(a.name=='torch' for a in getattr(v,'names',[])) or getattr(v,'module',None)=='torch') for v in ast.walk(tree)))
    final=free()
    if final<5.:raise MemoryError('Generated IO final runtime reserve5GiB')
    cpu_final=psutil.cpu_percent(interval=.15)*psutil.cpu_count(logical=True)/100
    if cpu_final+1>20:raise RuntimeError('Generated IO measured CPU finalcap20')
    print(json.dumps(dict(status='GENERATED_IO_BOUNDARY_CONTRACTS_PASS',count=len(checks),checks=checks,
        generated_payload_proofs=payload_proofs,new_fits=0,official_label_decodes=0,checkpoint_loads=0,
        real_data_numeric_executions=0,admission_free_gib=admission,final_free_gib=final,
        measured_total_cpu_used_cores_admission=cpu_admission,measured_total_cpu_used_cores_final=cpu_final,
        native_library_measurement=native,seconds=time.monotonic()-start,
        source_sha256={name:hashlib.sha256((H/name).read_bytes()).hexdigest() for name in ('run.py','io_boundary.py','test_generated_io.py')},
        diagnostic_source_sha256=hashlib.sha256((H.parent/'source.py').read_bytes()).hexdigest(),
        limitations='Generated reads prove selected decode intervals; compressed ZIP may decompress skipped bytes; no actual helper subprocess/resource/fault certificate'),indent=2,allow_nan=False))


if __name__=='__main__':main()
