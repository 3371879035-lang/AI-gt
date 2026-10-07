"""Independent evidence checks; no model fitting and no official promotion."""
from pathlib import Path
import argparse, hashlib, json
import importlib.util
import numpy as np
from run import read, write, sha, source_hashes, data_hashes, REPO, HERE, checked_baseline
from engine import fingerprint, generate_population, replay

def verify(out):
    out=Path(out);protocol=read(out/'PROTOCOL.json')
    assert sha(REPO/'CURRENT_BEST.json')==protocol['champion_pointer_sha256']
    assert data_hashes()==protocol['data_hashes']
    assert source_hashes()==read(out/'SOURCE_HASHES.json')
    for task in protocol['fold_tasks']: checked_baseline(task)
    nodes=read(out/'REAL_HISTORY.json')
    by_id={n['id']:n for n in nodes}; assert len(by_id)==len(nodes)
    fp=[fingerprint(n['recipe']) for n in nodes];assert len(fp)==len(set(fp))
    history=read(out/'IMPORTED_HISTORY.json');round_stats=[]
    for rd in sorted(out.glob('round_*')):
        if not (rd/'RESULTS.json').exists():continue
        stored=read(rd/'POPULATION.json');stats=read(rd/'DREAM_STATS.json')
        historical_source=stats['source_hashes']
        version=hashlib.sha256(json.dumps(historical_source,sort_keys=True).encode()).hexdigest()[:16]
        snapshot=out/'source_versions'/version
        for name,digest in historical_source.items():
            assert sha(snapshot/name)==digest,'historical source snapshot mismatch'
        module_path=snapshot/'work/massdream_rrsi_v2_20260926/engine.py'
        spec=importlib.util.spec_from_file_location('frozen_engine_'+version,module_path)
        engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
        batch=read(rd/'AGENT_PROPOSALS.json')
        proposals=batch if isinstance(batch,list) else batch.get('programs',batch.get('proposals'))
        r=int(rd.name.split('_')[1])
        fresh=engine.generate_population(history,n=4096,seed=260926+r*1009,round_index=r,proposals=proposals)
        assert fresh==stored,'program generation changed'
        original=read(rd/'REPLAY.json')
        assert len(original)==4096
        for index in (0,1,17,1023,4095):
            rr=engine.replay(fresh[index],history,budget=stats['replay_budget_seconds'])
            assert rr==original[index],'replay changed'
            assert rr['unknown_proposal_reward'] is None
            for event in rr['events']:
                assert event['revealed_at']>=event['launched_at']
        results=read(rd/'RESULTS.json')
        for n in results:
            assert n['source_hashes']==historical_source
            if n.get('parent_id'):
                assert n['parent_id'] in by_id
                assert by_id[n['parent_id']]['completed_at']<=n['started_at']
            for name,digest in n.get('prediction_hashes',{}).items():
                assert sha(out/'jobs'/n['id']/name)==digest
            for fold in n['fold_contract']:
                assert not set(fold['train']) & set(fold['valid'])
            if n['status']=='completed':
                assert abs(n['outcome']['delta_score']-n['outcome']['delta_iron']-n['outcome']['delta_time'])<1e-10
        history+=results
        round_stats.append({'round':r,'programs':len(fresh),'jobs':len(results),
            'replay_executed_max':max(x['executed_count'] for x in original),
            'effective_unique':len({fingerprint(p['recipe']) for p in fresh})})
    report={'passed':True,'nodes':len(nodes),'rounds':round_stats,
        'champion_unchanged':True,'competition_test_used_for_search':False,
        'generation_all_programs_verified':True,'replay_sampled_programs_per_round':5,
        'source_hashes':source_hashes(),
        'limit':'Internal evidence verification; no claim of improved official score or matched-budget search superiority.'}
    write(out/'VERIFICATION.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'runs'/'cpu_v2_01')
    print(json.dumps(verify(p.parse_args().out),ensure_ascii=False,indent=2))
