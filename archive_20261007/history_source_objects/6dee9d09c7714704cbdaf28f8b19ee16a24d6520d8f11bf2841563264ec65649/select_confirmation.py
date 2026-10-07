"""Freeze modified-target specialists; copied baseline columns are not discoveries."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run import read,write,now,sha

if __name__=='__main__':
    out=ROOT/'runs/cpu_v2_01'
    nodes=read(out/'REAL_HISTORY.json')
    if len(nodes)!=18 or any(n['status']!='completed' for n in nodes):
        raise ValueError('Wait for all three batches to finish')
    destination=out/'FROZEN_CONFIRMATION_SELECTION.json'
    if destination.exists():raise FileExistsError('Selection already frozen')
    if (out/'CONFIRMATION.json').exists():raise ValueError('Cannot select after confirmation')
    winners={max(nodes,key=lambda n:n['outcome']['delta_score'])['id']}
    for key,scope in [('delta_iron','iron'),('delta_time','time')]:
        pool=[n for n in nodes if n['recipe'].get('target_scope','both') in ('both',scope)]
        winners.add(max(pool,key=lambda n:n['outcome'][key])['id'])
    selected=[{k:n[k] for k in ('id','recipe','island','seed','parent_id','lineage_id','depth') if k in n}
              for n in nodes if n['id'] in winners]
    write(destination,selected)
    write(out/'CONFIRMATION_SELECTION_RULE.json',{'frozen_at':now(),
        'source_sha256':sha(__file__),'development_history_sha256':sha(out/'REAL_HISTORY.json'),
        'rule':'Best combined gain plus best actual modified Iron/Time component; exclude unchanged copied columns.',
        'reason_for_clarification':'A zero gain from a copied champion column is not a learned target specialist.',
        'confirmation_predictions_read_for_selection':False,'selected_ids':sorted(winners)})
    print('Frozen',sorted(winners))
