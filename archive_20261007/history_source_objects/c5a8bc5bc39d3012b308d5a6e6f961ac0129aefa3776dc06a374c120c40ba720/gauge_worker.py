"""Semantic log-Time channel effects from lawful official-FIT product experts."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse,importlib.util,time,traceback
from pathlib import Path
import numpy as np
import torch
from common import read,write,sha,block_network,disjoint
from gauge_profile import centered_profile
torch.set_num_threads(1)

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if(out/'RESULT.json').exists() or(out/'FAILED.json').exists():raise RuntimeError('Terminal job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Source changed')
        original=j['original'];source_out=Path(original['out']);r=read(source_out/'RESULT.json')
        if r['query_targets_present'] or not r['exact_model_replay'] or sha(original['data'])!=original['data_sha256']:raise ValueError('Invalid official teacher source')
        for p,h in original['source_contract'].items():
            if sha(p)!=h:raise ValueError('Source contract changed')
        with np.load(original['data'],allow_pickle=False) as z:
            if set(z.files)!={'fit_x','fit_y','fit_ids','query_x','query_ids','names'}:raise ValueError('Forbidden query targets')
            x,ids,names,fitids=[z[k].copy() for k in ('query_x','query_ids','names','fit_ids')]
        disjoint(ids,fitids);models=source_out/'restricted_bank/canonical_fits'/r['metadata']['identity'][:24]/'models'
        if sha(models/'ARTIFACT_MANIFEST.json')!=r['metadata']['models_manifest_sha256']:raise ValueError('Model manifest changed')
        manifest=read(models/'ARTIFACT_MANIFEST.json');source=Path(original['canonical_parent']).parent/'canonical_source/source/product/distribution.py'
        spec=importlib.util.spec_from_file_location('_channel_product_origin',source);dist=importlib.util.module_from_spec(spec);spec.loader.exec_module(dist)
        block_network();effects=[];preds=[];signature_names=None;decomposition_error=0.
        for seed in (260927,260928,260931,260932,260933,260934):
            checkpoint=models/f'expert_{seed}.pt'
            if sha(checkpoint)!=manifest['models'][checkpoint.name]:raise ValueError('Checkpoint changed')
            z=torch.load(checkpoint,map_location='cpu',weights_only=True);p=dist.validate_recipe(z['recipe'])
            if p['backbone']!='additive':raise ValueError('Named-channel representation requires actual additive backbone')
            model=dist._model(len(p['input_features']),np.ones((2,2)),z['cols'],p,z['seed']);model.load_state_dict(z['state_dict']);model.eval()
            pairs=['pair::'+a+'*'+b for a,b in p['pair_names']];coords=names.tolist()+pairs
            if signature_names is None:signature_names=np.array(coords)
            elif coords!=signature_names.tolist():raise ValueError('Different expert semantic coordinates')
            positions=[names.tolist().index(n) for n in p['input_features']];effect_positions=positions+list(range(len(names),len(coords)))
            arr=(x[:,positions]-np.array(z['center']))/np.array(z['scale']);outputs=[];pieces=[]
            for a in range(0,len(x),p['batch_size']):
                xx=torch.tensor(arr[a:a+p['batch_size']],dtype=torch.float32)
                with torch.no_grad():
                    h=model.backbone(xx);channel=torch.einsum('bfh,fho->bfo',h,model.median_head.weight)[:,:,0]/np.sqrt(h.shape[1])
                    yy=model(xx);yy=yy[:,0,1] if yy.ndim==3 else yy[:,0]
                    recomposed=torch.exp(torch.clamp(model.log_center[0]+model.median_head.bias[0]+channel.sum(1),-25.,25.))
                decomposition_error=max(decomposition_error,float((recomposed-yy).abs().max()))
                outputs.append(yy.numpy())
                def channels(a):
                    with torch.no_grad():
                        hidden=model.backbone(a)
                        return torch.einsum('bfh,fho->bfo',hidden,model.median_head.weight)[:,:,0]/np.sqrt(hidden.shape[1])
                pair_positions=[(p['input_features'].index(a),p['input_features'].index(b)) for a,b in p['pair_names']]
                profile=centered_profile(xx,channels,len(p['input_features']),pair_positions)
                if not torch.equal(centered_profile(torch.zeros_like(xx[:1]),channels,len(p['input_features']),pair_positions),torch.zeros_like(profile[:1])):raise ValueError('Zero-origin effect invariant failed')
                pieces.append(profile.numpy())
            expanded=np.zeros((len(x),len(coords)));expanded[:,effect_positions]=np.concatenate(pieces);effects.append(expanded);preds.append(np.concatenate(outputs))
        if sha(source_out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Teacher result changed')
        with np.load(source_out/'prediction.npz',allow_pickle=False) as z:
            if not np.array_equal(z['query_ids'],ids):raise ValueError('Query identity changed')
            expected=z['functions'][:,2:].T.copy()
        drift=float(np.max(np.abs(np.array(preds)-expected)))
        if drift>1e-4 or decomposition_error>1e-3:raise ValueError('Expert/channel decomposition not reproduced')
        signature=np.mean(effects,axis=0)
        if not np.isfinite(signature).all():raise ValueError('Invalid signature')
        np.savez_compressed(out/'signature.npz',query_ids=ids,signature=signature,signature_names=signature_names)
        write(out/'RESULT.json',dict(id=j['id'],status='completed',query_targets_present=False,fit_query_disjoint=True,teacher_input_sha256=original['data_sha256'],teacher_result_sha256=sha(source_out/'RESULT.json'),model_manifest_sha256=sha(models/'ARTIFACT_MANIFEST.json'),signature_sha256=sha(out/'signature.npz'),expert_replay_exact=np.array_equal(np.array(preds,dtype=np.float64),expected),expert_replay_max_drift=drift,channel_decomposition_max_error=decomposition_error,rows=len(ids),named_channels=len(signature_names),representation='zero-centered main effects and ANOVA pair effects',zero_origin_exact=True,elapsed_seconds=time.monotonic()-start))
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
