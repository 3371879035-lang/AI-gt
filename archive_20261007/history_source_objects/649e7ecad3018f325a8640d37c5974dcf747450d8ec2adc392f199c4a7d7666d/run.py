"""Finite sequential controller; no numeric imports or targets. No automatic fit retries."""
import pathlib,subprocess,sys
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
        if child.wait()!=0:raise RuntimeError('Child failed: preserve evidence, no fit/replay retry '+script)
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
def finish_cold():
    c.gate('cold');p=c.primitives();reports={};cold={}
    for stage in c.STAGES:
        stage_settings=[]
        for arm in c.ARMS:
            d=c.H/'PRIVATE'/arm/stage;reports[arm+'/'+stage]=c.persisted(d);stage_settings.append(c.read(d/'SETTINGS.json'))
        from metadata_contracts import pair_initial
        pair_initial(stage_settings)
    for arm in c.ARMS:
        for stage in c.STAGES:
            d=c.H/'PRIVATE'/arm/stage
            if (d/'COLD_COMPLETE.json').is_file():
                entry=c.read(d/'COLD_COMPLETE.json');receipt=c.read(entry['receipt'])
                if c.sha(entry['receipt'])!=entry['sha256'] or receipt['persisted_sha256']!=c.sha(d/'PERSISTED.json') or c.sha(entry['fresh_path'])!=receipt['fresh_sha256']:raise ValueError('Completed cold drift')
                cold[arm+'/'+stage]=entry;continue
            attempt=p['cold_attempts.py'].new_attempt(d,stage,c.lookup,c.identity(__file__))
            reservation=launch('cold_worker.py',[arm,stage,attempt.name],attempt/'START.json',attempt/'COLD.log')
            r=c.read(attempt/'RECEIPT.json')
            if not p['reservations.py'].same(r['identity'],reservation['identity']) or r['persisted_sha256']!=c.sha(d/'PERSISTED.json') or r['expected_sha256']!=c.sha(d/'EXPECTED.npy') or r['fresh_sha256']!=c.sha(attempt/'FRESH.npy') or r['terminal_model_restores']!=1:raise ValueError('Actual complete cold identity/state/output')
            cold[arm+'/'+stage]=dict(receipt=str(attempt/'RECEIPT.json'),sha256=c.sha(attempt/'RECEIPT.json'),fresh_path=str(attempt/'FRESH.npy'))
            c.write(d/'COLD_COMPLETE.json',cold[arm+'/'+stage],exclusive=True)
    if sum(r['actual_fit_calls'] for r in reports.values())!=4:raise ValueError('Exactly4 real stage fits')
    c.write(c.H/'PAIR_COMPLETE.json',dict(status='FIXED20_PAIR_AND4_FRESH_TERMINAL_STATES_COMPLETE',actual_fit_calls=4,epochs_per_state=20,fresh_states=4,
        optimizer_updates=sum(r['optimizer_updates'] for r in reports.values()),training_vjps=sum(r['training_vjps'] for r in reports.values()),
        sharpness_vjps=sum(r['sharpness_vjps'] for r in reports.values()),persisted={k:c.sha(c.H/'PRIVATE'/k/'PERSISTED.json') for k in reports},
        cold=cold,query_truth_decoded_in_workers=0,outer_scored=False,requires_independent_scorer=True),exclusive=True)
def pair():
    c.gate('pair');complete=c.read(c.H/'REPLAY_COMPLETE.json')
    for stage in c.STAGES:
        if complete['receipts'][stage]!=c.sha(c.H/'REPLAY'/stage/'REPLAY.json'):raise ValueError('Frozen actual replay')
        c.packet(stage)
    c.write(c.H/'PAIR_START.json',c.identity(__file__),exclusive=True)
    for arm in c.ARMS:
        for stage in c.STAGES:
            d=c.H/'PRIVATE'/arm/stage;launch('fit_worker.py',[arm,stage],d/'START.json',d/'FIT.log');c.persisted(d)
    finish_cold()
if __name__=='__main__':
    if sys.argv[1:]==['--preflight']:
        c.gate('preflight',inputs=True);print('STDLIB GATE VERIFIED; zero numeric decode/load/fit')
    elif sys.argv[1:]==['--replay']:replay()
    elif sys.argv[1:]==['--pair']:pair()
    elif sys.argv[1:]==['--resume-cold']:finish_cold()
    elif sys.argv[1:]==['--score']:
        c.gate('scorer');launch('scorer.py',[],c.H/'SCORER_START.json',c.H/'SCORER.log')
    else:raise ValueError('Explicit preflight/replay/pair/resume-cold/score only')
