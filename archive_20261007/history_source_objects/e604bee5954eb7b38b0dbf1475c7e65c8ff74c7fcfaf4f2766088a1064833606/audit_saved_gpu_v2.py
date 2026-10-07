"""Independent frozen-state decoder audit. No query labels exist on this host."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import psutil
import torch
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from episode_net import EpisodeTransformer
from engine import configure,tensor_hash,write,sha

def decode(packet,state):
    net=EpisodeTransformer(23,packet['config']).cuda()
    net.load_state_dict(state['model']);net.eval()
    x=packet['x'].cuda();cat=packet['cat'].cuda();labels=packet['tasks'].cuda()
    query=packet['query_x'].cuda();qc=packet['query_cat'].cuda()
    pred=np.empty((len(query),2),np.float64)
    with torch.no_grad():
        for j in [0,1]:
            banks=[]
            for ix in packet['banks']:
                indices=ix[:packet['config']['support_bank_size']]
                known=torch.ones((1,21),dtype=torch.bool,device='cuda')
                task=torch.tensor([21+j],device='cuda')
                c=net.prepare_context(x[indices][None],cat[indices][None],labels[indices,21+j][None],known,task)
                values=[]
                for first in range(0,len(query),32):
                    result=net.query_from_context(query[first:first+32][None],qc[first:first+32][None],c)
                    values.append(result[0].cpu().numpy().astype(float))
                banks.append(np.concatenate(values))
            normalized=np.sum(np.stack(banks)/len(banks),axis=0)
            pred[:,j]=np.exp(normalized*float(packet['target_std'][j])+float(packet['target_mean'][j]))
    return pred

def main():
    a=argparse.ArgumentParser();a.add_argument('--plan',required=True);args=a.parse_args()
    plan=json.loads(Path(args.plan).read_text());out=ROOT/'audit_v2'
    out.mkdir(exist_ok=True)
    if (out/'AUDIT_DRIVER.json').exists():raise RuntimeError('Audit already recorded; no duplicate')
    me=psutil.Process();write(out/'AUDIT_DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),
        cmdline=me.cmdline(),source_sha256=sha(__file__)))
    start=time.monotonic();rows=[]
    try:
        configure()
        for name,h in plan['source_hashes'].items():assert sha(ROOT/'source'/name)==h
        packets={}
        for item in plan['segments']:
            folder=Path(item['out']);r=json.loads((folder/'RESULT.json').read_text())
            assert sha(folder/'RESULT.json')==item['result_sha256']
            assert hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()==item['canonical_RESULT_sha256']
            j=json.loads((ROOT/'jobs'/f"{r['id']}.json").read_text())
            assert r['source_hashes']==plan['source_hashes']
            assert sha(j['packet'])==j['packet_sha256']==r['packet_sha256']
            scope=r['scope']
            if scope not in packets:packets[scope]=torch.load(j['packet'],map_location='cpu',weights_only=False)
            p=packets[scope];assert p['query_truth_physically_absent']
            assert not set(p['fit_ids'])&set(p['query_ids'])
            for step in j['prediction_points']:
                path=folder/f'step{step:05d}.pt';prediction=folder/f'prediction{step:05d}.npz'
                state=torch.load(path,map_location='cpu',weights_only=False)
                assert state['steps']==step and state['input_packet_sha256']==j['packet_sha256']
                assert state['model_sha256']==tensor_hash(state['model'])
                assert state['optimizer']['state'] and len(state['trace'])==step
                assert state['query_truth_physically_absent'] and state['torch_cuda_rng']
                assert all(x['risk']==r['risk'] for x in state['trace'])
                saved=np.load(prediction,allow_pickle=False);actual=decode(p,state)
                assert np.array_equal(saved['query_ids'],np.array(p['query_ids']))
                assert np.array_equal(actual,saved['prediction']),'Saved GPU decoder not exact'
                if step==r['completed_steps']:
                    assert sha(path)==r['checkpoint_sha256'] and sha(prediction)==r['prediction_sha256']
                rows.append(dict(id=r['id'],step=step,checkpoint_sha256=sha(path),
                    prediction_sha256=sha(prediction),saved_decoder_exact=True,
                    complete_optimizer_and_sampler_states_present=True))
            trace=json.loads((folder/'STAGES.json').read_text())
            assert trace==state['trace']
            write(out/'PROGRESS.json',dict(completed_saved_checkpoints=len(rows)))
        write(out/'AUDIT_COMPLETED.json',dict(passed=True,rows=rows,
            selected_and_intermediate_saved_states_audited=True,full_training_trajectories_rebuilt=False,
            query_truth_physically_absent=True,elapsed_seconds=time.monotonic()-start,
            source_sha256=sha(__file__),plan_sha256=sha(args.plan)))
    except Exception:
        import traceback
        write(out/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),model_quality_failure=False));raise
if __name__=='__main__':main()
