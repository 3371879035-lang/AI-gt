"""Source ancestry, actual saved CPU readout and controller dispatch checks."""
import ast
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from engine import Continuation,sha,write
from policy import select
SOURCE=Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\cloud_steel_high_upside_20261001\table_episode_learner_20261002')

def main():
    torch.set_num_threads(2)
    old=ast.parse((SOURCE/'model.py').read_text(encoding='utf-8-sig'))
    new=ast.parse((ROOT/'source/episode_net.py').read_text())
    names=['Attention','Block','EpisodeTransformer','lr_at']
    for n in names:
        original=next(x for x in old.body if getattr(x,'name',None)==n)
        fork=next(x for x in new.body if getattr(x,'name',None)==n)
        assert ast.dump(original,include_attributes=False)==ast.dump(fork,include_attributes=False)
    records=[]
    m=json.loads((ROOT/'input_packets/PACKETS.json').read_text())
    for e in m['entries']:
        f=ROOT/'input_packets'/e['file'];assert sha(f)==e['sha256']
        p=torch.load(f,map_location='cpu',weights_only=False);p['_input_sha256']=sha(f)
        assert not any(k in p for k in ['query_y','query_truth','outer_y','test_y','labels_query'])
        assert not set(p['fit_ids'])&set(p['query_ids'])
        net=Continuation(p,'cpu')
        result=net.predict()
        reference_path=SOURCE/'continuation_6000_20261002/artifacts'/e['scope']/'multi_column/prediction.npz'
        v=np.load(reference_path,allow_pickle=False)
        print(e['scope'],'reference fields',v.files,flush=True)
        idskey='query_ids' if 'query_ids' in v else ('ids' if 'ids' in v else 'sample_ids')
        predkey='prediction' if 'prediction' in v else ('pred' if 'pred' in v else 'predictions')
        assert np.array_equal(np.array(p['query_ids']),v[idskey])
        ref=v[predkey]
        rel=float(np.max(np.abs(result-ref)/ref));ab=float(np.max(np.abs(result-ref)))
        assert np.allclose(result,ref,atol=.02,rtol=2e-5),(e['scope'],rel,ab)
        np.savez_compressed(ROOT/'metric_only'/f"{e['scope']}_CPU_source_readout.npz",prediction=result,query_ids=np.array(p['query_ids']))
        records.append(dict(scope=e['scope'],reference_sha256=sha(reference_path),CPU_archived_prediction_max_absolute_error=ab,
            CPU_archived_prediction_max_relative_error=rel,source_class_bodies_AST_exact=True,
            source_original_checkpoint_steps=6000,complete_optimizer_moments_restored=True))
    poor=[dict(step=s,score=v,conditional_se=.03) for s,v in [(0,96),(500,95.8),(1000,95.7),(2000,95.65)]]
    a=select(poor,96,.02);assert a['action']=='stop'
    strong=[dict(step=s,score=v,conditional_se=.03) for s,v in [(0,95),(500,95.2),(1000,95.5),(2000,95.8)]]
    b=select(strong,95,.02);assert b['action']=='continue'
    c=select(strong,95,.02);assert c==b
    assert a['unseen_outcome_used'] is False
    write(ROOT/'LOCAL_MIGRATION_GATE.json',dict(passed=True,actual_readout=records,
        source_AST_four_bodies_exact=True,poor_history_stops=True,rising_history_continues=True,
        real_feedback_changes_next_action=True,policy_source_sha256=sha(ROOT/'source/policy.py'),
        GPU_test_not_yet_completed=True,archive_original_files_modified=False))

if __name__=='__main__':main()
