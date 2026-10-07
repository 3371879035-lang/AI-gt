"""Minimal separate finite0fit gate: exactly one full19 replay per current stage."""
import subprocess,sys
import anchor_common as c
def launch(script,args,start,log):
    p=c.primitives();guard=c.guard(p);guard.admission();settings=c.profile()
    import psutil
    launcher=p['reservations.py'].Launcher(c.R/'runtime/OWNED_START_RESERVATIONS',c.lookup,
        lambda:(c.free(),psutil.cpu_percent(interval=.15)*(__import__('os').cpu_count() or 1)/100),c.identity(__file__),
        cpu_cap=settings['total_cpu_cap'],minimum_gib=settings['preimport_min_gib'],reserve_gib=settings['runtime_reserve_gib'])
    cmd=[sys.executable,'-X','utf8','-B',str(c.H/script),*args,'--reservation-token','{reservation_token}'];handles=[]
    def spawn(argv):
        target=c.own(log);target.parent.mkdir(parents=True,exist_ok=True);f=target.open('x',encoding='utf-8');handles.append(f)
        return subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        child,reservation=launcher.launch(cmd,start,c.sha(c.H/script),c.source_hash(),spawn,budget=1.4)
        c.write(c.own(log).with_suffix('.RESERVATION.json'),reservation,exclusive=True)
        if child.wait()!=0:raise RuntimeError('Child failed; preserve evidence, no retry '+script)
        if not p['reservations.py'].same(c.read(start),reservation['identity']):raise ValueError('Actual helper identity matches ledger')
        return reservation
    finally:
        for f in handles:f.close()
def replay():
    c.gate('replay',inputs=True);c.write(c.H/'REPLAY_START.json',c.identity(__file__),exclusive=True)
    for stage in c.STAGES:
        d=c.H/'REPLAY'/stage;launch('prepare_worker.py',[stage],d/'START.json',d/'REPLAY.log');c.packet(stage)
    c.write(c.H/'REPLAY_COMPLETE.json',dict(status='BOTH_ACTUAL_FULL19_REPLAYS_READY',new_fit_calls=0,
        receipts={s:c.sha(c.H/'REPLAY'/s/'REPLAY.json') for s in c.STAGES}),exclusive=True)
if __name__=='__main__':
    if sys.argv[1:]==['--preflight']:
        c.gate('preflight',inputs=True);print('STDLIB REPLAY SOURCE GATE ONLY; zero numeric work')
    elif sys.argv[1:]==['--replay']:replay()
    else:raise ValueError('Explicit source preflight or bounded two-stage0fit replay only')
