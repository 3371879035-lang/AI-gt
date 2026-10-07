"""One independent terminal restore; complete query function recomputed, target-free."""
import sys
import anchor_common as c
def cold(arm,stage,attempt,token):
    if arm not in c.ARMS or stage not in c.STAGES:raise ValueError('Frozen real state')
    c.gate('cold');d=c.own(c.H/'PRIVATE'/arm/stage);a=c.own(d/(stage+'_COLD_ATTEMPTS')/attempt)
    c.verify_reservation(__file__,a/'START.json',token);p=c.primitives();guard=c.guard(p);guard.admission();c.native()
    receipt=c.persisted(d)
    if not p['cold_attempts.py'].inspect_identity(c.read(d/'START.json'),c.lookup)['exited']:raise ValueError('Fit must actually exit before independent cold')
    c.write(a/'START.json',c.identity(__file__),exclusive=True);mutex=p['execution_mutex.py'].acquire(c.R/'runtime')
    try:
        import numpy as np,torch
        torch.set_num_interop_threads(1)
        limits,native=c.native_check();guard.check()
        with np.load(d/'INPUT.npz',allow_pickle=False) as z:
            if set(z.files)!={'X','query_ids','names'}:raise ValueError('No cached base or query truth in cold input')
            x,ids,names=z['X'].copy(),z['query_ids'].tolist(),z['names'].tolist()
        from full_replayer import FullFunction
        from learner import restore,state_hash
        function=FullFunction(stage);model=restore(d/'MODEL.joblib')
        terminal=c.read(d/'TRAJECTORY_MANIFEST.json')['states'][-1]
        if model.epochs!=20 or state_hash(model.network)!=terminal['state_sha256']:raise ValueError('Genuine saved terminal state restore')
        def predict(a,q):
            guard.check();parent=function.predict(a,names,q,'excluded_query')
            return model.predict(a,parent)
        fresh=predict(x,ids);expected=np.load(d/'EXPECTED.npy',allow_pickle=False)
        if not np.array_equal(fresh,expected):raise ValueError('Same order independent fresh exact; no fallback')
        reverse=list(range(len(ids)-1,-1,-1));rev=predict(x[reverse],[ids[i] for i in reverse])
        batch=np.vstack([predict(x[i:i+73],ids[i:i+73]) for i in range(0,len(ids),73)])
        revdiff=abs(rev-fresh[reverse]);batchdiff=abs(batch-fresh)
        from metadata_contracts import cold_errors
        errorproof=cold_errors(True,float(max(revdiff[:,0].max(),batchdiff[:,0].max())),float(max(revdiff[:,1].max(),batchdiff[:,1].max())))
        for name,value in (('FRESH.npy',fresh),('REVERSED.npy',rev),('BATCHED.npy',batch)):
            with (a/name).open('xb') as f:np.save(f,value,allow_pickle=False)
        guard.check();c.gate('cold')
        c.write(a/'RECEIPT.json',dict(status='TERMINAL_REAL_STATE_FRESH_EXACT_ORDER_BATCH_WITHIN_DECLARED_PRECISION',arm=arm,stage=stage,
            identity=c.identity(__file__),source_sha256=c.source_hash(),model_sha256=c.sha(d/'MODEL.joblib'),input_sha256=c.sha(d/'INPUT.npz'),
            expected_sha256=c.sha(d/'EXPECTED.npy'),fresh_sha256=c.sha(a/'FRESH.npy'),persisted_sha256=c.sha(d/'PERSISTED.json'),
            reverse_prediction_sha256=c.sha(a/'REVERSED.npy'),batch_prediction_sha256=c.sha(a/'BATCHED.npy'),
            reverse_max_error_ton=float(revdiff[:,0].max()),reverse_max_error_min=float(revdiff[:,1].max()),
            batch_max_error_ton=float(batchdiff[:,0].max()),batch_max_error_min=float(batchdiff[:,1].max()),
            precision_proof=errorproof,new_fit_calls=0,terminal_model_restores=1,full19_forward_calls=function.canonical_forward_calls,
            teacher_query_truth_decoded=0,resources=guard.report(),native=native),exclusive=True)
    finally:mutex.close()
if __name__=='__main__':
    if len(sys.argv)!=6 or sys.argv[4]!='--reservation-token':raise ValueError('Owned reserved cold only')
    cold(*sys.argv[1:4],sys.argv[5])
