"""Synthetic graph resource measurement only. Never reads official arrays.

Frozen scientific source is loaded unchanged. Observation wrappers forward every
argument to original graph/solver functions; no recipe or dtype is changed.
"""
import gc,json,os,pathlib,subprocess,sys,threading,time
sys.dont_write_bytecode=True
P=pathlib.Path(__file__).resolve().parent;H=P.parent
sys.path.insert(0,str(H))
import common as c
CASES=('random_geometry','all_ties_max_categories')
PROFILE_RESERVATION_GIB=.9
def memory():
    import psutil
    p=psutil.Process();m=p.memory_info()._asdict()
    return dict(time=time.monotonic(),rss_bytes=m['rss'],kernel_peak_rss_bytes=m.get('peak_wset'),
        private_bytes=m.get('private'),kernel_peak_commit_bytes=m.get('peak_pagefile'),
        available_gib=psutil.virtual_memory().available/2**30)
class Monitor:
    def __init__(self,d):
        self.d=d;self.stop=threading.Event();self.samples=[];self.phase='before_numeric_import';self.lock=threading.Lock()
    def start(self):
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
    def loop(self):
        import psutil
        settings=c.profile();logical=os.cpu_count() or 1
        while not self.stop.is_set():
            m=memory();m['phase']=self.phase
            m['busy_cores']=psutil.cpu_percent(interval=.1)*logical/100
            with self.lock:self.samples.append(m)
            if m['available_gib']<settings['runtime_reserve_gib'] or m['busy_cores']>settings['total_cpu_cap']:
                c.write(self.d/'ABORT.json',dict(status='OWN_PROFILE_RESOURCE_ABORT',sample=m,official_fit_calls=0,
                        official_arrays_decoded=0,identity=c.identity(__file__)),exclusive=True)
                os._exit(73)
            self.stop.wait(.1)
    def finish(self):
        self.stop.set();self.thread.join();return self.samples
def verify(token,start):
    me=c.identity(__file__);deadline=time.monotonic()+5;ledger=c.R/'runtime/OWNED_START_RESERVATIONS/LEDGER.json';p=c.primitives()
    while time.monotonic()<deadline:
        if ledger.exists():
            entries=[e for e in c.read(ledger)['entries'] if e['state']=='LAUNCHED' and e.get('identity',{}).get('pid')==me['pid']]
            if entries:
                if len(entries)!=1:raise ValueError('One own profile reservation')
                e=entries[0]
                if (e['token']!=token or not p['reservations.py'].same(e['identity'],me) or e['helper_sha256']!=c.sha(__file__)
                    or e['source_sha256']!=c.SCI_HASH or e['budget_gib']!=PROFILE_RESERVATION_GIB or e['native_threads']!=1
                    or e['start_path']!=str(start) or e['cmdline']!=me['cmdline']):raise ValueError('Synthetic child reservation identity/source/budget')
                return
        time.sleep(.05)
    raise ValueError('No profile reservation; zero synthetic fit')
def child(role,case,token):
    if role not in ('fit','cold') or case not in CASES:raise ValueError('Fixed synthetic roles/cases')
    d=c.own(P/case/role);d.mkdir(parents=True,exist_ok=True);verify(token,d/'START.json')
    if c.sha(H/'science.py')!=c.SCI_HASH:raise ValueError('Frozen science changed')
    p=c.primitives();guard=c.guard(p);guard.admission();c.native()
    c.write(d/'START.json',c.identity(__file__),exclusive=True)
    held=p['execution_mutex.py'].acquire(c.R/'runtime')
    monitor=Monitor(d);phases=[];solves=[];graphs=[];tick=time.monotonic();synthetic_fits=0;restores=0
    def mark(phase):
        monitor.phase=phase;phases.append(dict(phase=phase,elapsed_seconds=time.monotonic()-tick,**memory()))
    monitor.start()
    try:
        mark('before_numeric_import');science=c.load(H/'science.py','_resource_science');np=science.backend()[0]
        limits,native=c.native_check();mark('numeric_import_complete')
        original_backend=science.backend;original_graph=science.build_graph
        def observed_backend():
            np,cdist,sparse,original_solve=original_backend()
            def observed_solve(matrix,rhs):
                monitor.phase='sparse_solve';start=time.monotonic();before=memory()
                out=original_solve(matrix,rhs)
                solves.append(dict(matrix_shape=list(matrix.shape),matrix_nnz=int(matrix.nnz),rhs_bytes=int(rhs.nbytes),
                   matrix_storage_bytes=int(matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes),
                   matrix_data_dtype=str(matrix.data.dtype),matrix_index_dtype=str(matrix.indices.dtype),
                   elapsed_seconds=time.monotonic()-start,before=before,after=memory()))
                return out
            return np,cdist,sparse,observed_solve
        def observed_graph(z):
            monitor.phase='graph_distance_support_sparse';start=time.monotonic();before=memory()
            result=original_graph(z);matrix,degree,band=result
            graphs.append(dict(transformed_shape=list(z.shape),matrix_shape=list(matrix.shape),nnz=int(matrix.nnz),
              graph_storage_bytes=int(matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes),
              degree_band_bytes=int(degree.nbytes+band.nbytes),elapsed_seconds=time.monotonic()-start,before=before,after=memory()))
            return result
        science.backend=observed_backend;science.build_graph=observed_graph
        base=P/case
        if role=='fit':
            n,q=1376,689;names=['synthetic_'+str(i) for i in range(21)]+['spout_no']
            if case=='random_geometry':
                rng=np.random.default_rng(1729);x=rng.normal(size=(n,22));query=rng.normal(size=(q,22))
                x[:,21]=rng.integers(0,5,n);query[:,21]=rng.integers(0,5,q)
            else:
                # All numeric coordinates tied; every FIT category is distinct.
                # All pair distances tie at kth, hence the maximum dense support;
                # also expands the nominal transform to its maximum legal width.
                x=np.zeros((n,22));x[:,21]=np.arange(n)
                query=np.zeros((q,22));query[:,21]=n+np.arange(q)
            time_labels=40+5*np.sin(np.arange(n)*.031);fit_ids=list(range(n));query_ids=list(range(n,n+q))
            mark('synthetic_arrays_generated');monitor.phase='fit'
            model=science.fit(fit_x=x,fit_time=time_labels,names=names,fit_ids=fit_ids,arm='screened_multihop_labels');synthetic_fits=1
            mark('fit_complete');monitor.phase='state_json_serialization'
            c.write(base/'GENERATED_MODEL.json',model.state(),exclusive=True);mark('state_saved')
            with (base/'GENERATED_INPUT.npz').open('xb') as f:np.savez(f,X=query,ids=query_ids)
            monitor.phase='query';expected=model.predict(query,query_ids);mark('query_complete')
            with (base/'GENERATED_EXPECTED.npy').open('xb') as f:np.save(f,expected,allow_pickle=False)
            certificate=model.certificate;exact=None
        else:
            previous=c.read(base/'fit/START.json')
            if not p['cold_attempts.py'].inspect_identity(previous,c.lookup)['exited']:raise ValueError('Synthetic FIT process still live')
            monitor.phase='state_json_restore';state=c.read(base/'GENERATED_MODEL.json');model=science.Model.restore(state);restores=1
            del state;gc.collect();mark('cold_restore_complete')
            with np.load(base/'GENERATED_INPUT.npz',allow_pickle=False) as z:query,ids=z['X'],z['ids']
            monitor.phase='cold_query';fresh=model.predict(query,ids.tolist());mark('cold_query_complete')
            expected=np.load(base/'GENERATED_EXPECTED.npy',allow_pickle=False);order=np.arange(len(ids))[::-1]
            reversed_prediction=model.predict(query[order],ids[order].tolist());mark('reverse_query_complete')
            batched=np.concatenate([model.predict(query[i:i+73],ids[i:i+73].tolist()) for i in range(0,len(query),73)]);mark('batch_query_complete')
            exact=bool(np.array_equal(fresh,expected) and np.array_equal(reversed_prediction,fresh[order]) and np.array_equal(batched,fresh))
            if not exact:raise ValueError('Synthetic fresh/order/batch exactness')
            certificate=model.certificate
        guard.check();mark('finished');samples=monitor.finish()
        c.write(d/'REPORT.json',dict(status='COMPLETE_SYNTHETIC_RESOURCE_MEASUREMENT',case=case,role=role,
            official_arrays_decoded=0,official_fit_calls=0,official_model_loads=0,synthetic_fit_calls=synthetic_fits,
            synthetic_model_restores=restores,science_sha256=c.SCI_HASH,profiler_sha256=c.sha(__file__),
            ready_sha256_unchanged=c.sha(H/'READY.json'),identity=c.identity(__file__),native=native,
            phases=phases,memory_samples=samples,graph=graphs,sparse_solve=solves,certificate=certificate,
            elapsed_seconds=time.monotonic()-tick,fresh_order_batch_exact=exact,final_memory=memory(),
            provisional_profiling_reservation_gib=PROFILE_RESERVATION_GIB,
            note='Synthetic diagnostics only; no evidence of real-data generalization or authorized official fit'),exclusive=True)
    except BaseException as error:
        monitor.finish();c.write(d/'FAILURE.json',dict(status='SYNTHETIC_PROFILE_FAILED',error=repr(error),phases=phases,
            official_fit_calls=0,synthetic_completed_fits=synthetic_fits,official_arrays_decoded=0,identity=c.identity(__file__)),exclusive=True);raise
    finally:held.close()
def launch(role,case):
    p=c.primitives();settings=c.profile();d=P/case/role;d.mkdir(parents=True,exist_ok=True)
    import psutil
    scheduler=p['reservations.py'].Launcher(c.R/'runtime/OWNED_START_RESERVATIONS',c.lookup,
          lambda:(c.free(),psutil.cpu_percent(interval=.15)*(os.cpu_count() or 1)/100),c.identity(__file__),
          cpu_cap=settings['total_cpu_cap'],minimum_gib=5.9,reserve_gib=5)
    cmd=[sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--child',role,case,'{reservation_token}']
    handles=[]
    def spawn(argv):
        h=(d/'child.log').open('x',encoding='utf-8');handles.append(h)
        return subprocess.Popen(argv,stdout=h,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        process,reservation=scheduler.launch(cmd,d/'START.json',c.sha(__file__),c.SCI_HASH,spawn,budget=PROFILE_RESERVATION_GIB)
        c.write(d/'RESERVATION.json',reservation,exclusive=True);c.write(d/'LAUNCH.json',reservation['identity'],exclusive=True)
        code=process.wait()
        if code or not (d/'REPORT.json').exists():raise RuntimeError('Synthetic child failed; no numerical retry: '+str(code))
        report=c.read(d/'REPORT.json')
        if not p['reservations.py'].same(report['identity'],reservation['identity']):raise ValueError('Synthetic receipt process identity')
        return report
    finally:
        for h in handles:h.close()
def main():
    if (P/'START.json').exists():raise ValueError('One resource profile execution; preserve old results, no repeat')
    if (H/'PAIR_START.json').exists() or (H/'PREPARE_START.json').exists():raise ValueError('Formal execution started; coordinate with root first')
    c.write(P/'START.json',dict(identity=c.identity(__file__),purpose='SYNTHETIC_RESOURCE_ONLY',ready_sha256=c.sha(H/'READY.json'),
        science_sha256=c.sha(H/'science.py'),official_fit_calls=0,official_arrays_decoded=0),exclusive=True)
    results={}
    try:
        for case in CASES:
            for role in ('fit','cold'):results[case+'/'+role]=launch(role,case)
    except c.primitives()['reservations.py'].Deferred as error:
        c.write(P/'SUMMARY.json',dict(status='RESOURCE_DEFERRED_SYNTHETIC_PROFILE',error=str(error),complete_roles=list(results),official_fit_calls=0,official_arrays_decoded=0),exclusive=True);return
    def peak(record,key):
        values=[x.get(key) for x in record['phases']+record['memory_samples']+[record['final_memory']]]
        return max((x for x in values if x is not None),default=0)
    summaries={k:dict(kernel_peak_rss_gib=peak(v,'kernel_peak_rss_bytes')/2**30,
        sampled_peak_rss_gib=peak(v,'rss_bytes')/2**30,kernel_peak_commit_gib=peak(v,'kernel_peak_commit_bytes')/2**30,
        sampled_peak_private_gib=peak(v,'private_bytes')/2**30,
        min_global_available_gib=min(x['available_gib'] for x in v['phases']+v['memory_samples']),
        elapsed_seconds=v['elapsed_seconds'],report_sha256=c.sha(P/k/'REPORT.json')) for k,v in results.items()}
    c.write(P/'SUMMARY.json',dict(status='COMPLETE_SYNTHETIC_GRAPH_RESOURCE_PROFILE',roles=summaries,
        official_fit_calls=0,official_arrays_decoded=0,official_model_loads=0,synthetic_fit_calls=2,synthetic_cold_model_restores=2,
        science_sha256=c.sha(H/'science.py'),ready_sha256_unchanged=c.sha(H/'READY.json'),
        unknown_worker_default_changed=False,formal_graph_budget_changed=False,native_threads=1,
        fit_shape=[1376,22],query_shape=[689,22],max_transformed_shape=[1376,1398],
        analytic_storage_note='Dense kth ties stress n(n-1) edges; max nominal levels n. Sparse solver hidden workspace and allocator/OS variation are measured, not claimed rigorously bounded.'),exclusive=True)
    print(json.dumps(c.read(P/'SUMMARY.json'),indent=2))
if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--child':child(*sys.argv[2:])
    elif sys.argv[1:]==['--profile']:main()
    else:raise ValueError('Explicit synthetic --profile or reserved --child only')
