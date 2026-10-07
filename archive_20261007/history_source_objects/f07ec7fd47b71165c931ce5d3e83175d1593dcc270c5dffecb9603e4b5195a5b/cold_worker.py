"""One independent process restores one real persisted state; target-free IO."""
import sys
import common as c
def cold(arm,stage,attempt,token):
    c.gate('cold');p=c.primitives()
    if arm not in c.ARMS or stage not in c.STAGES:raise ValueError('Fixed state')
    d=c.own(c.H/'PRIVATE'/arm/stage);a=c.own(d/(stage+'_COLD_ATTEMPTS')/attempt)
    c.verify_reservation(__file__,a/'START.json',token);guard=c.guard(p);guard.admission();c.native()
    receipt=c.persisted(d)
    if not p['cold_attempts.py'].inspect_identity(c.read(d/'START.json'),c.lookup)['exited']:raise RuntimeError('Fit process still live')
    c.write(a/'START.json',c.identity(__file__),exclusive=True)
    held=p['execution_mutex.py'].acquire(c.R/'runtime')
    try:
        science=c.load(c.H/'science.py','_fresh_graph');np=science.backend()[0];limits,native=c.native_check();guard.check()
        with np.load(d/'INPUT.npz',allow_pickle=False) as z:
            if set(z.files)!={'X','parent','query_ids'}:raise ValueError('Target-free cold input')
            x,parent,ids=z['X'],z['parent'],z['query_ids']
        model=science.Model.restore(c.read(d/'MODEL.json'))
        def predict(x,parent,ids):
            out=parent.copy();out[:,1]=model.predict(x,ids.tolist());return out
        same=predict(x,parent,ids);expected=np.load(d/'EXPECTED.npy',allow_pickle=False)
        order=np.arange(len(x))[::-1];reordered=predict(x[order],parent[order],ids[order])
        batched=np.vstack([predict(x[i:i+73],parent[i:i+73],ids[i:i+73]) for i in range(0,len(x),73)])
        if not np.array_equal(same,expected) or not np.array_equal(reordered,same[order]) or not np.array_equal(batched,same):raise ValueError('Fresh, order, batch exactness; no overlap/fallback')
        with (a/'FRESH.npy').open('xb') as f:np.save(f,same,allow_pickle=False)
        guard.check();c.gate('cold')
        c.write(a/'RECEIPT.json',dict(status='ONE_FRESH_REAL_STATE_EXACT',identity=c.identity(__file__),science_sha256=c.SCI_HASH,
                model_sha256=c.sha(d/'MODEL.json'),input_sha256=c.sha(d/'INPUT.npz'),expected_sha256=c.sha(d/'EXPECTED.npy'),
                fresh_sha256=c.sha(a/'FRESH.npy'),persisted_sha256=c.sha(d/'PERSISTED.json'),actual_fit_calls=0,model_restores=1,
                query_truth_decoded=0,order_exact=True,batch_exact=True,fresh_exact=True,resources=guard.report(),native=native),exclusive=True)
    finally:held.close()
if __name__=='__main__':
    if len(sys.argv)!=6 or sys.argv[4]!='--reservation-token':raise ValueError('Controller reservation required')
    cold(*sys.argv[1:4],sys.argv[5])
