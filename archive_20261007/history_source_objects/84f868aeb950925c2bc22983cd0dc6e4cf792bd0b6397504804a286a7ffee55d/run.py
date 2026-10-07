"""Source-only paired dev0 engineering; no execution without root hash gate."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import ctypes,hashlib,importlib.util,pathlib,json,time,subprocess,types,argparse,traceback
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
ARMS=('diagonal','transitions');GATE=ROOT/'reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def safe(v):
    if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if hasattr(v,'tolist'):return safe(v.tolist())
    return v
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(safe(v),indent=2,allow_nan=False)+'\n','utf-8')
def ram():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.avail/2**30
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def stopped():
    if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Owned task STOP')
def bind(preimport=True):
    stopped();g=json.loads(GATE.read_text('utf-8'));plan=json.loads((SOURCE/'PROPOSAL.json').read_text('utf-8'))
    if g.get('status')!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING' or g['engineering_helper_sha256']!=sha(__file__) or g['proposal_sha256']!=sha(SOURCE/'PROPOSAL.json'):raise ValueError('Root gate')
    if not {'main.py','synthetic_contracts.py','SYNTHETIC_REPORT.json','MODEL_DECISION.md','PROTOCOL.json','HISTORY_BINDINGS.json'}.issubset(g['source_files']):raise ValueError('Complete gated source')
    for n,h in g['source_files'].items():
        if sha(SOURCE/n)!=h:raise ValueError('Source drift '+n)
    for n,h in plan['input_bindings'].items():
        if sha(ROOT/n)!=h:raise ValueError('Input drift '+n)
    initial=ram()
    if preimport and initial<5.9:raise MemoryError('Preimport5.9GiB')
    return g,plan,initial
def numeric(model,x):
    import torch
    q=torch.from_numpy(model.prep.transform(x[:32]));net=model.net;rows=[]
    for p,index in [(net.core,(0,0,0,1)),(net.core,(2,3,2,2)),(net.main,(5,)),(net.out,(1,))]:
        def objective():return ((model.center+model.scale*net(q,model.c['arm'])).clamp_min(.001)/model.scale).mean()
        net.zero_grad();v=objective();v.backward();grad=float(p.grad[index]);old=float(p[index].detach());h=1e-6
        try:
            with torch.no_grad():p[index]=old+h
            plus=float(objective().detach())
            with torch.no_grad():p[index]=old-h
            minus=float(objective().detach())
        finally:
            with torch.no_grad():p[index]=old
        fd=(plus-minus)/(2*h);err=abs(grad-fd)
        if err>1e-5:raise ValueError('Actual served FD')
        rows.append(dict(index=list(index),analytic=grad,numerical=fd,error=err))
    return rows
def arm_run(arm,cold=None):
    gate,plan,initial=bind();import psutil
    idle=psutil.cpu_count(logical=True)*(1-psutil.cpu_percent(interval=.5)/100)
    if idle<3:raise RuntimeError('Start idle>=3/cap20')
    import numpy as np,torch
    torch.set_num_threads(1);m=load(SOURCE/'main.py','_owned_function_train');p=HERE/'PRIVATE'/arm;p.mkdir(parents=True,exist_ok=True)
    if cold:
        with (p/(cold+'_COLD_START.json')).open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),executable=sys.executable,command=psutil.Process().cmdline(),sys_argv=list(sys.argv),helper_sha256=sha(__file__),source_sha256=sha(SOURCE/'main.py'),native_threads=1,core_cap=20,reserved_cores=2,preimport_gib=initial,initial_idle=idle,cold=cold),f)
        with np.load(p/(cold+'_COLD_INPUT.npz'),allow_pickle=False) as z:
            if set(z.files)!={'X','parent'}:raise ValueError('Cold target-free')
            np.save(p/(cold+'_FRESH.npy'),m.Model.load(p/(cold+'_model.pt')).predict(z['X'],z['parent']))
        bind(False);return
    with (p/'START.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),executable=sys.executable,command=psutil.Process().cmdline(),sys_argv=list(sys.argv),helper_sha256=sha(__file__),source_sha256=sha(SOURCE/'main.py'),native_threads=1,core_cap=20,reserved_cores=2,preimport_gib=initial,initial_idle=idle),f)
    tick=time.monotonic();minimum=initial;rss=0.;last_cpu=tick;process=psutil.Process();phases={};calls=0
    def reserve():
        nonlocal minimum,rss,last_cpu
        stopped();now=ram();minimum=min(minimum,now);rss=max(rss,process.memory_info().rss/2**30)
        if now<5:raise MemoryError('Runtime5GiB')
        if time.monotonic()-last_cpu>=15:
            last_cpu=time.monotonic();busy=psutil.cpu_count(logical=True)*psutil.cpu_percent(interval=.2)/100
            if busy>20:raise RuntimeError('Observed total CPU cap20 exceeded; owned task failclosed')
            print(json.dumps(dict(arm=arm,elapsed=last_cpu-tick,min_gib=minimum,busy_logical=busy)),flush=True)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(x)!=protocol['rows']:raise ValueError('Schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')};parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition')
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!=plan['parent_recipe_hash'] or meta.get('full_training_weights_used') is not False:raise ValueError('Parent legality')
    adapter=load(ROOT/'service_objective/teacher_adapter.py','_owned_selective');y=adapter.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Label boundary')
    worker=load(ROOT/'worker_template.py','_original_learning_calls')
    def instrument(*args,**kw):
        nonlocal calls
        if args[0]!={'arm':arm} or args[7]!=2026100301:raise ValueError('Fixed config/seed')
        phase='selection' if kw.get('selection_y') is not None else 'refit'
        if phase in phases or calls>=2:raise ValueError('Only2calls')
        calls+=1;begin=time.monotonic();kw['callback']=reserve;out=m.fit_predict(*args,**kw);reserve()
        if out['diagnostics']['actual_origin_solves']!=25 or out['diagnostics']['actual_origin_IRLS_solves']!=24 or out['diagnostics']['actual_origin_ridge_initializations']!=1 or out['diagnostics']['optimizer_epochs']>400:raise ValueError('Budget')
        phases[phase]=dict(seconds=time.monotonic()-begin,fit_rows=len(args[1]),optimizer_epochs=out['diagnostics']['optimizer_epochs'],optimizer_steps=out['diagnostics']['optimizer_steps'],origin_solves=25,origin_IRLS_solves=24,origin_ridge_initializations=1)
        write(p/(phase+'_CURVES.json'),dict(curves=out['curves'],origin_curve=out['origin_curve'],selected_settings=out['selected_settings'],diagnostics=out['diagnostics']));return out
    selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),{'arm':arm},x,y,parents,names,indices,2026100301,callback=reserve)
    if calls!=2 or not np.isnan(y[va]).all() or len(final['curves'])!=selected['selected_settings']['epochs']+1:raise ValueError('Ownrefit clock')
    states={};FD={};domains={}
    for tag,out,rows,qr,parent in [('selected',selected,a,b,parents['selection_valid_pred']),('refit',final,tr,va,parents['valid_pred']),('learned',selected,a,b,parents['selection_valid_pred'])]:
        model=out['learned_model'] if tag=='learned' else out['model']
        if model.prep.state()!=m.Prep(x[rows],names).state() or model.center!=float(np.median(y[rows,1])) or model.scale!=max(float(np.std(y[rows,1])),1e-3):raise ValueError('Ownfit prep/target statistics')
        FD[tag]=numeric(model,x[rows])
        if tag!='learned':states[tag]=dict(prep=model.prep.state(),center=model.center,scale=model.scale,fit_idx=rows.tolist())
        for domain,dr in [('fit',rows),('query_features',qr)]:domains[tag+'_'+domain]=model.diagnostics(x[dr])
        model.save(p/(tag+'_model.pt'));expected=model.predict(x[qr],parent);same=m.Model.load(p/(tag+'_model.pt')).predict(x[qr],parent)
        if not np.array_equal(expected,same) or not np.array_equal(expected[:,0],parent[:,0]):raise ValueError('Cold/Iron')
        if not np.isfinite(expected).all() or (expected<=0).any():raise ValueError('Finite positive')
        if not np.array_equal(model.predict(x[qr][::-1],parent[::-1])[::-1],expected):raise ValueError('Query roworder')
        if not np.allclose(model.predict(x[qr][:1],parent[:1]),expected[:1],rtol=0,atol=1e-9):raise ValueError('Singleton')
        np.savez(p/(tag+'_COLD_INPUT.npz'),X=x[qr],parent=parent);np.save(p/(tag+'_EXPECTED.npy'),expected);reserve()
        if ram()<5.9:raise MemoryError('Fresh preimport5.9')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--arm',arm,'--cold',tag],capture_output=True,text=True,encoding='utf-8');write(p/(tag+'_COLD_PROCESS.json'),dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
        if cp.returncode or not np.array_equal(np.load(p/(tag+'_FRESH.npy'),allow_pickle=False),expected):raise ValueError('Fresh cold')
    bind(False);reserve()
    report=dict(status='PAIRED_ARM_COMPLETE_LOCAL_ONLY',arm=arm,selection_W07_inner_min=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean()),selected_inner_min=float(np.abs(selected['prediction'][:,1]-y[b,1]).mean()),selected_settings=selected['selected_settings'],natural_best_inner_min=selected['diagnostics']['natural_best_inner_min'],initial_net_sha256=selected['diagnostics']['initial_net_sha256'],selection_curves=selected['curves'],refit_curves=final['curves'],selection_origin=selected['origin_curve'],refit_origin=final['origin_curve'],actual_domains=domains,FD=FD,fit_states=states,phases=phases,actual_fits=calls,total_optimizer_epochs=sum(v['optimizer_epochs'] for v in phases.values()),total_origin_solves=50,total_origin_IRLS_solves=48,total_origin_ridge_initializations=2,min_available_gib=minimum,max_rss_gib=rss,seconds=time.monotonic()-tick,same_fresh_cold=True,Iron_bitwise=True,outer_targets_decoded=False,outer_scored=False,native_threads=1,core_cap=20,reserved_cores=2,source_before_after_equal=True)
    write(p/'REPORT.json',report);write(HERE/(arm+'_COMPACT.json'),{k:report[k] for k in ('status','arm','selection_W07_inner_min','selected_inner_min','selected_settings','actual_fits','total_optimizer_epochs','total_origin_solves','total_origin_IRLS_solves','total_origin_ridge_initializations','same_fresh_cold','outer_scored','outer_targets_decoded','min_available_gib','max_rss_gib')})
def launch():
    gate,plan,initial=bind();import psutil
    cores=psutil.cpu_count(logical=True)
    if cores!=22:raise RuntimeError('Fixed22logical admission needs separate review')
    idle=cores*(1-psutil.cpu_percent(interval=1)/100)
    mode='parallel' if initial>=7.5 and idle>=4 else 'sequential'
    if idle<3:raise RuntimeError('DEFERRED_CPU')
    HERE.mkdir(parents=True,exist_ok=True)
    with (HERE/'LAUNCH_STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(mode=mode,pid=os.getpid(),create_time=psutil.Process().create_time(),executable=sys.executable,command=psutil.Process().cmdline(),sys_argv=list(sys.argv),helper_sha256=sha(__file__),source_sha256=sha(SOURCE/'main.py'),initial_gib=initial,idle_cores=idle,core_cap=20,reserved_cores=2,native_threads=1,preimport_min_gib=5.9,runtime_reserve_gib=5,maximum_fits=4,maximum_optimizer_epochs=1600,maximum_origin_solves=100,maximum_origin_IRLS_solves=96,maximum_origin_ridge_initializations=4),f)
    owned=[];streams=[];results=[]
    def start(arm):
        stopped();idle=cores*(1-psutil.cpu_percent(interval=1)/100);available=ram()
        if idle<3 or available<5.9:raise RuntimeError('DEFERRED_NO_RETRY')
        command=[sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--arm',arm]
        log=(HERE/(arm+'.log')).open('x',encoding='utf-8');streams.append(log);p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));owned.append(p)
        write(HERE/(arm+'_PROCESS.json'),dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),executable=sys.executable,command=command,launcher_sys_argv=list(sys.argv),helper_sha256=sha(__file__),source_sha256=sha(SOURCE/'main.py'),available_gib=available,idle_cores=idle,native_threads=1,core_cap=20,reserved_cores=2))
        return p
    try:
        if mode=='parallel':
            jobs=[(arm,start(arm)) for arm in ARMS]
            for arm,p in jobs:results.append(dict(arm=arm,exit_code=p.wait()))
        else:
            for arm in ARMS:
                p=start(arm);code=p.wait();results.append(dict(arm=arm,exit_code=code))
                if code:break
    finally:
        for p in owned:
            if p.poll() is None:p.wait()
        for log in streams:log.close()
    if len(results)!=2 or any(v['exit_code'] for v in results):raise RuntimeError('Incomplete/no retry')
    reports={arm:json.loads((HERE/'PRIVATE'/arm/'REPORT.json').read_text('utf-8')) for arm in ARMS}
    if reports['diagonal']['initial_net_sha256']!=reports['transitions']['initial_net_sha256'] or reports['diagonal']['selection_origin']!=reports['transitions']['selection_origin'] or reports['diagonal']['refit_origin']!=reports['transitions']['refit_origin']:raise ValueError('Matched origin/init')
    if sum(r['actual_fits'] for r in reports.values())!=4 or sum(r['total_optimizer_epochs'] for r in reports.values())>1600 or sum(r['total_origin_solves'] for r in reports.values())!=100 or sum(r['total_origin_IRLS_solves'] for r in reports.values())!=96 or sum(r['total_origin_ridge_initializations'] for r in reports.values())!=4:raise ValueError('Paired budget')
    bind(False);write(HERE/'COMPACT/PAIRED.json',dict(status='COMPLETE_PENDING_ROOT_REVIEW',arms={arm:json.loads((HERE/(arm+'_COMPACT.json')).read_text('utf-8')) for arm in ARMS},actual_fits=4,outer_scored=False,all_development_reused=True,benefit_established=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS);parser.add_argument('--cold',choices=['selected','refit','learned']);args=parser.parse_args()
    try:
        if args.cold and not args.arm:raise ValueError('Cold arm required')
        if args.arm:arm_run(args.arm,args.cold)
        else:launch()
    except Exception as e:write(HERE/(('PRIVATE/'+args.arm+'/') if args.arm else '')/'ERROR.json',dict(status='FAIL_CLOSED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),outer_scored=False));raise
