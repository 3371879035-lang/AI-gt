"""Evaluate the frozen, one-shot R09 composition on existing hashed predictions."""
import sys
from pathlib import Path
import numpy as np
import controller as c
from composition import transfer


def main():
    plan=c.read(c.HERE/'ROUND03_DECISION.json')
    if c.sha(c.HERE/'composition.py')!=plan['composition_sha256']:
        raise ValueError('Frozen composition changed')
    if (c.HERE/'TRANSFER_RESULT.json').exists():
        raise FileExistsError('One-shot result already exists')
    b=c.WORK/'structural_dream_20260927_r08_honest'
    sys.path.insert(0,str(b));import research as r
    sys.path.insert(0,str(r.DATA.parent));import core
    truth=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)
    ys=[];preds=[];refs=[];rows=[];hashes={}
    for fold in ('dev0','dev1','dev2'):
        d=b/'runs'/fold;protocol=c.read(d/'PROTOCOL.json');batch=c.read(d/'BATCH.json')
        r.verify_hashes(protocol['inputs']);r.verify_hashes(batch['source_hashes'])
        jmap={j['id']:j for j in batch['jobs']}
        original=[];transferred=[]
        for seed in (260927,260928):
            arrays=[]
            for name in (f'champion_expert_{seed}',f'R08_paired_attention_s{seed}',f'R08_main_only_s{seed}'):
                p=d/'jobs'/name/'prediction.npz';result=c.read(p.with_name('result.json'))
                assert result['completed_at']<=plan['created_at']
                arrays.append(r.verify_result(jmap[name],result,protocol,p))
                hashes[str(p.relative_to(c.WORK))]=c.sha(p)
            original.append(arrays[0]);transferred.append(transfer(*arrays))
        with np.load(protocol['fold']['path']) as z:mdv2=z['pred'].copy()
        ref=mdv2.copy();ref[:,1]=.5*mdv2[:,1]+.5*np.mean(original,0)[:,1]
        pred=mdv2.copy();pred[:,1]=.5*mdv2[:,1]+.5*np.mean(transferred,0)[:,1]
        y=truth[protocol['fold']['valid']];ys.append(y);preds.append(pred);refs.append(ref)
        m=r.metric(y,pred);rm=r.metric(y,ref)
        rows.append(dict(fold=fold,metrics=m,reference=rm,delta=m['score']-rm['score']))
    m=r.metric(np.concatenate(ys),np.concatenate(preds));rm=r.metric(np.concatenate(ys),np.concatenate(refs))
    out=dict(rows=rows,metrics=m,reference=rm,delta=m['score']-rm['score'],
        source_hashes=hashes,composition_sha256=plan['composition_sha256'],
        training_jobs=0,new_model_fit=False,confirmation_used=False,weights_searched=False,
        official_best=96.5067,caveat='Adaptive development-only composition after R08; not independent confirmation.')
    c.write(c.HERE/'TRANSFER_RESULT.json',out)
    print({k:out[k] for k in ('metrics','delta','training_jobs')})
    print([(v['fold'],v['delta']) for v in rows])


if __name__=='__main__':main()
