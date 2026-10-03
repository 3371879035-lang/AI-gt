"""Sequential resource-reserved finite controller. No numeric imports or labels."""
import subprocess,sys
import common as c
def launch(script,args,start,log):
    p=c.primitives();guard=c.guard(p);guard.admission()
    import psutil
    settings=c.profile()
    scheduler=p['reservations.py'].Launcher(c.R/'runtime/OWNED_START_RESERVATIONS',c.lookup,
            lambda:(c.free(),psutil.cpu_percent(interval=.15)*( __import__('os').cpu_count() or 1)/100),c.identity(__file__),
            cpu_cap=settings['total_cpu_cap'],minimum_gib=settings['preimport_min_gib'],reserve_gib=settings['runtime_reserve_gib'])
    cmd=[sys.executable,'-X','utf8','-B',str(c.H/script),*args,'--reservation-token','{reservation_token}']
    handles=[]
    def spawn(argv):
        target=c.own(log);target.parent.mkdir(parents=True,exist_ok=True)
        h=target.open('x',encoding='utf-8');handles.append(h)
        return subprocess.Popen(argv,stdout=h,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        child,reservation=scheduler.launch(cmd,start,c.sha(c.H/script),c.SCI_HASH,spawn,budget=settings['default_unknown_worker_gib'])
        c.write(c.own(start).parent/'LAUNCH.json',reservation['identity'],exclusive=True)
        c.write(c.own(log).with_suffix('.RESERVATION.json'),reservation,exclusive=True)
        code=child.wait()
        if code!=0:raise RuntimeError('Child failed; retain evidence, no fit retry: '+script)
        return reservation
    finally:
        for h in handles:h.close()
def finish_cold():
    c.gate('controller');p=c.primitives();reports={};cold={}
    for arm in c.ARMS:
        for stage in c.STAGES:reports[arm+'/'+stage]=c.persisted(c.H/'PRIVATE'/arm/stage)
    for arm in c.ARMS:
        for stage in c.STAGES:
            d=c.H/'PRIVATE'/arm/stage
            if (d/'COLD_COMPLETE.json').exists():
                done=c.read(d/'COLD_COMPLETE.json');r=c.read(done['receipt'])
                if c.sha(done['receipt'])!=done['sha256'] or r['persisted_sha256']!=c.sha(d/'PERSISTED.json') or c.sha(done['fresh_path'])!=r['fresh_sha256']:raise ValueError('Completed cold drift')
                cold[arm+'/'+stage]=dict(receipt=done['receipt'],sha256=done['sha256']);continue
            attempt=p['cold_attempts.py'].new_attempt(d,stage,c.lookup,c.identity(__file__))
            reservation=launch('cold_worker.py',[arm,stage,attempt.name],attempt/'START.json',attempt/'COLD.log')
            r=c.read(attempt/'RECEIPT.json')
            if (not p['reservations.py'].same(r['identity'],reservation['identity']) or r['persisted_sha256']!=c.sha(d/'PERSISTED.json')
                or r['model_sha256']!=c.sha(d/'MODEL.json') or r['input_sha256']!=c.sha(d/'INPUT.npz')
                or r['expected_sha256']!=c.sha(d/'EXPECTED.npy') or r['fresh_sha256']!=c.sha(attempt/'FRESH.npy')
                or r['science_sha256']!=c.SCI_HASH or r['model_restores']!=1 or not all(r[k] for k in ('fresh_exact','order_exact','batch_exact'))):
                raise ValueError('Fresh process identity and exact persisted/input/output binding')
            cold[arm+'/'+stage]=dict(receipt=str(attempt/'RECEIPT.json'),sha256=c.sha(attempt/'RECEIPT.json'))
            c.write(d/'COLD_COMPLETE.json',dict(**cold[arm+'/'+stage],fresh_path=str(attempt/'FRESH.npy')),exclusive=True)
    if sum(r['actual_fit_calls'] for r in reports.values())!=4 or sum(r['sparse_solves'] for r in reports.values())!=2:raise ValueError('Exact four-fit/two-solve budget')
    c.write(c.H/'PAIR_COMPLETE.json',dict(status='FIXED_PAIR_SAVED_AND_FOUR_FRESH_STATES_VERIFIED',fit_calls=4,sparse_solves=2,
            fresh_states=4,epochs=0,optimizer_updates=0,vjp_calls=0,persisted={k:c.sha(c.H/'PRIVATE'/k/'PERSISTED.json') for k in reports},
            cold=cold,inner_truth_decoded_in_fit_or_cold=0,outer_scored=False,requires_independent_scorer=True),exclusive=True)
def pair():
    c.gate('controller');c.read(c.H/'PREPARED.json')
    c.write(c.H/'PAIR_START.json',c.identity(__file__),exclusive=True)
    for arm in c.ARMS:
        for stage in c.STAGES:
            d=c.H/'PRIVATE'/arm/stage
            reservation=launch('fit_worker.py',[arm,stage],d/'START.json',d/'FIT.log')
            if not c.primitives()['reservations.py'].same(c.read(d/'START.json'),reservation['identity']):raise ValueError('Fit identity binding')
            c.persisted(d)
    finish_cold()
if __name__=='__main__':
    if sys.argv[1:]==['--preflight']:
        c.gate('preflight',verify_inputs=True);print('STDLIB SOURCE GATE ONLY; zero fit/load/decode')
    elif sys.argv[1:]==['--pair']:pair()
    elif sys.argv[1:]==['--resume-cold']:finish_cold()
    else:raise ValueError('Explicit --preflight or --pair only; prepare/scorer are separate roles')
