"""Unstarted transitions only; separately frozen root gate required; no pair completion claim."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import ctypes,hashlib,importlib.util,pathlib,json,time,subprocess,types,argparse,traceback
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
ARMS=('transitions',);GATE=ROOT/'reviews/FUNCTION_TRAIN_UNSTARTED_TRANSITIONS_ROOT_GATE.json'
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
    if g.get('status')!='ROOT_APPROVED_ONE_UNSTARTED_TRANSITIONS_SELECTION_OWNREFIT' or g.get('actual_fits_authorized')!=2 or g.get('root_read_entire_helper_and_protocol') is not True:raise ValueError('New root approval required')
    for key,name in [('helper_sha256','run.py'),('protocol_sha256','PROTOCOL.json'),('manifest_sha256','SOURCE_MANIFEST.json'),('AST_report_sha256','AST_REPORT.json')]:
        if g.get(key)!=sha(HERE/name):raise ValueError('Exact independent frozen gate '+name)
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text('utf-8'))
    for rel,h in manifest['bound_sha256'].items():
        target=ROOT/rel
        if not target.resolve().is_relative_to(ROOT.resolve()) or sha(target)!=h:raise ValueError('Source/input/evidence drift '+rel)
    oldarm=SOURCE/'actual_engineering/PRIVATE/transitions'
    if oldarm.exists():raise ValueError('Original transitions directory state changed; no restart')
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
    if arm!='transitions':raise ValueError('Unstarted transitions only')
    gate,plan,initial=bind();import psutil
    cores=psutil.cpu_count(logical=True)
    if cores!=22:raise RuntimeError('Fixed22logical admission')
    idle=cores*(1-psutil.cpu_percent(interval=.5)/100)
    if idle<3:raise RuntimeError('Start idle>=3/cap20')
    m=load(SOURCE/'main.py','_owned_function_train')
    import numpy as np,torch
    torch.set_num_threads(1);p=HERE/'PRIVATE'/arm;p.mkdir(parents=True,exist_ok=True)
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
        calls+=1;begin=time.monotonic();kw['callback']=reserve;out=m.fit_predict(*args,**kw)
        if out['diagnostics']['actual_origin_solves']!=25 or out['diagnostics']['actual_origin_IRLS_solves']!=24 or out['diagnostics']['actual_origin_ridge_initializations']!=1 or out['diagnostics']['optimizer_epochs']>400:raise ValueError('Budget')
        phases[phase]=dict(seconds=time.monotonic()-begin,fit_rows=len(args[1]),optimizer_epochs=out['diagnostics']['optimizer_epochs'],optimizer_steps=out['diagnostics']['optimizer_steps'],origin_solves=25,origin_IRLS_solves=24,origin_ridge_initializations=1)
        write(p/(phase+'_CURVES.json'),dict(curves=out['curves'],origin_curve=out['origin_curve'],selected_settings=out['selected_settings'],diagnostics=out['diagnostics']))
        # Save each returned model immediately, before another fit or any cold child.
        stage_models=[('selected',out['model']),('learned',out['learned_model'])] if phase=='selection' else [('refit',out['model'])]
        for tag,model in stage_models:model.save(p/(tag+'_model.pt'))
        for tag,model in stage_models:
            expected=model.predict(args[4],args[5])
            np.savez(p/(tag+'_COLD_INPUT.npz'),X=args[4],parent=args[5])
            np.save(p/(tag+'_EXPECTED.npy'),expected,allow_pickle=False)
            write(p/(tag+'_FIT_EVIDENCE.json'),dict(phase=phase,fit_rows=len(args[1]),fit_idx=(a if phase=='selection' else tr).tolist(),query_idx=(b if phase=='selection' else va).tolist(),prep=model.prep.state(),center=model.center,scale=model.scale,model_sha256=sha(p/(tag+'_model.pt')),expected_sha256=sha(p/(tag+'_EXPECTED.npy')),cold_input_sha256=sha(p/(tag+'_COLD_INPUT.npz')),outer_targets_decoded=False))
        write(p/'PARTIAL_FIT_STATUS.json',dict(status='PARTIAL_PRESERVED_NO_RETRY',calls=calls,completed_phases=phases,outer_scored=False,paired_complete=False))
        reserve();return out
    selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),{'arm':arm},x,y,parents,names,indices,2026100301,callback=reserve)
    if calls!=2 or not np.isnan(y[va]).all() or len(final['curves'])!=selected['selected_settings']['epochs']+1:raise ValueError('Ownrefit clock')
    states={};FD={};domains={}
    for tag,out,rows,qr,parent in [('selected',selected,a,b,parents['selection_valid_pred']),('refit',final,tr,va,parents['valid_pred']),('learned',selected,a,b,parents['selection_valid_pred'])]:
        model=out['learned_model'] if tag=='learned' else out['model']
        if model.prep.state()!=m.Prep(x[rows],names).state() or model.center!=float(np.median(y[rows,1])) or model.scale!=max(float(np.std(y[rows,1])),1e-3):raise ValueError('Ownfit prep/target statistics')
        FD[tag]=numeric(model,x[rows])
        if tag!='learned':states[tag]=dict(prep=model.prep.state(),center=model.center,scale=model.scale,fit_idx=rows.tolist())
        for domain,dr in [('fit',rows),('query_features',qr)]:domains[tag+'_'+domain]=model.diagnostics(x[dr])
        expected=model.predict(x[qr],parent);same=m.Model.load(p/(tag+'_model.pt')).predict(x[qr],parent)
        if not np.array_equal(expected,same) or not np.array_equal(expected[:,0],parent[:,0]):raise ValueError('Cold/Iron')
        if not np.isfinite(expected).all() or (expected<=0).any():raise ValueError('Finite positive')
        if not np.array_equal(model.predict(x[qr][::-1],parent[::-1])[::-1],expected):raise ValueError('Query roworder')
        if not np.allclose(model.predict(x[qr][:1],parent[:1]),expected[:1],rtol=0,atol=1e-9):raise ValueError('Singleton')
        reserve()
    write(p/'ALL_MODELS_PERSISTED.json',dict(tags=['selected','refit','learned'],actual_fits=calls,outer_targets_decoded=False))
    for tag in ('selected','refit','learned'):
        expected=np.load(p/(tag+'_EXPECTED.npy'),allow_pickle=False)
        if ram()<5.9:raise MemoryError('Fresh preimport5.9')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--actual','--arm',arm,'--cold',tag],capture_output=True,text=True,encoding='utf-8');write(p/(tag+'_COLD_PROCESS.json'),dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
        if cp.returncode or not np.array_equal(np.load(p/(tag+'_FRESH.npy'),allow_pickle=False),expected):raise ValueError('Fresh cold')
    bind(False);reserve()
    report=dict(status='UNSTARTED_TRANSITIONS_COMPLETE_LOCAL_ONLY',paired_complete=False,diagonal_refit_and_terminal_unavailable=True,benefit_established=False,candidate=False,arm=arm,selection_W07_inner_min=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean()),selected_inner_min=float(np.abs(selected['prediction'][:,1]-y[b,1]).mean()),selected_settings=selected['selected_settings'],natural_best_inner_min=selected['diagnostics']['natural_best_inner_min'],initial_net_sha256=selected['diagnostics']['initial_net_sha256'],selection_curves=selected['curves'],refit_curves=final['curves'],selection_origin=selected['origin_curve'],refit_origin=final['origin_curve'],actual_domains=domains,FD=FD,fit_states=states,phases=phases,actual_fits=calls,total_optimizer_epochs=sum(v['optimizer_epochs'] for v in phases.values()),total_origin_solves=50,total_origin_IRLS_solves=48,total_origin_ridge_initializations=2,min_available_gib=minimum,max_rss_gib=rss,seconds=time.monotonic()-tick,same_fresh_cold=True,Iron_bitwise=True,outer_targets_decoded=False,outer_scored=False,native_threads=1,core_cap=20,reserved_cores=2,source_before_after_equal=True)
    write(p/'REPORT.json',report);write(HERE/(arm+'_COMPACT.json'),{k:report[k] for k in ('status','arm','selection_W07_inner_min','selected_inner_min','selected_settings','actual_fits','total_optimizer_epochs','total_origin_solves','total_origin_IRLS_solves','total_origin_ridge_initializations','same_fresh_cold','outer_scored','outer_targets_decoded','min_available_gib','max_rss_gib')})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actual',action='store_true');parser.add_argument('--arm',choices=ARMS,default='transitions');parser.add_argument('--cold',choices=['selected','refit','learned']);args=parser.parse_args()
    if not args.actual:raise SystemExit('SOURCE ONLY: --actual and independent exact root gate required')
    try:arm_run(args.arm,args.cold)
    except Exception as e:
        write(HERE/'PRIVATE/transitions/ERROR.json',dict(status='FAIL_CLOSED_PARTIAL_PRESERVED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),outer_scored=False,paired_complete=False));raise
