"""Specialize independent full FIT replay; no unknown scores or reselection."""
from common import ROOT
dest=ROOT/'audit_channel_v26.py'
if dest.exists():raise FileExistsError('Prepared audit source already exists')
s=(ROOT/'audit_sequential_v25.py').read_text(encoding='utf8')
s=s.replace("phase=ROOT/'sequential_origin_v25'","phase=ROOT/'channel_origin_v26'")
s=s.replace('from sequential_model import create,state_hash','from router import create\nfrom sequential_model import state_hash')
s=s.replace("r['config']['method']=='sequential_attention'","r['config']['method'] in ('sequential_attention','channel_normalization')")
start=s.index("        pairs=[]\n        for origin in ('time','direct'):")
end=s.index("    replay=read(phase/'POLICY_REPLAY.json')",start)
s=s[:start]+'''        pairs=[]
        for origin in ('time','direct'):
            names=[f'S_{origin}_uniform',f'S_{origin}_sparse',f'N_{origin}_uniform_processing',f'N_{origin}_sparse_processing',f'N_{origin}_sparse_all']
            values={n:inner[n] for n in names}
            if len({s['curves'][0]['initial_parameter_sha256'] for s in values.values()})!=1:
                raise ValueError('Actual common parameter initialization')
            for mode in ('uniform','sparse'):
                old=phase.parent/'sequential_origin_v25/results'/f'inner_S_{origin}_{mode}_{fold}'
                now=phase/'results'/f'inner_S_{origin}_{mode}_{fold}'
                if read(old/'CURVES.json')!=read(now/'CURVES.json') or read(old/'STAGES.json')!=read(now/'STAGES.json'):
                    raise ValueError('Old LN full trajectory changed')
            def score(name):return values[name]['curves'][-1]['selection']['score']
            pairs.append(dict(origin=origin,actual_paired_linear_affine_initialization=True,
                completed_inner_scores={k:s['curves'][-1]['selection']['score'] for k,s in values.items()},
                completed_FIT_scores={k:s['curves'][-1]['training']['score'] for k,s in values.items()},
                chosen_steps={k:s['chosen_step'] for k,s in values.items()},
                uniform_processing_minus_actual_LN=score(f'N_{origin}_uniform_processing')-score(f'S_{origin}_uniform'),
                sparse_processing_minus_actual_LN=score(f'N_{origin}_sparse_processing')-score(f'S_{origin}_sparse'),
                sparse_all_minus_processing=score(f'N_{origin}_sparse_all')-score(f'N_{origin}_sparse_processing')))
        comparisons.append(dict(fold=fold,strong_actual_inner=parent,paired=pairs,
            deltas_vs_strong={row['role']:row['delta_vs_actual_previous_winner'] for row in outer['rows'] if row['fold']==fold and row['role'].startswith(('S_','N_'))}))
''' +s[end:]
s=s.replace("if __name__=='__main__':audit()","if __name__=='__main__':\n    try:audit()\n    except Exception:\n        import traceback\n        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()))\n        raise")
dest.write_text(s,encoding='utf8')
print(dest)
