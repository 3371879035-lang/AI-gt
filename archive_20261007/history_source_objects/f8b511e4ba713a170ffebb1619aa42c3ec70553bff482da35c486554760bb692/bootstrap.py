"""Seal official training data and matched local references; no competition tests."""
from pathlib import Path
import json,hashlib,shutil
from datetime import datetime
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,v):Path(path).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8')
def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Session already prepared')
    old=REPO/'research/overnight_20261001';p=json.loads((old/'data/protocol.json').read_text('utf-8'))
    reference=json.loads((old/'BASELINE_IDENTITY.json').read_text('utf-8'))
    source=Path(p['source_data'])
    for name,h in p['source_hashes'].items():
        if sha(source/name)!=h:raise ValueError('Official training provenance changed')
    for d in ['data','data/parents','jobs','logs','results','snapshots','proposals']: (ROOT/d).mkdir(parents=True,exist_ok=True)
    if sha(old/'data/dataset.npz')!=p['dataset_sha256']:raise ValueError('Frozen official train dataset changed')
    shutil.copy2(old/'data/dataset.npz',ROOT/'data/dataset.npz')
    shutil.copy2(old/'data/protocol.json',ROOT/'data/protocol.json')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:
        if z['X'].shape!=(2754,22) or z['y'].shape!=(2754,2):raise ValueError('Unexpected dataset')
    for ref in reference['references']:
        path=Path(ref['verified_original']);dest=ROOT/'data/parents'/ref['fold'];dest.mkdir()
        if sha(path)!=ref['prediction_sha256'] or sha(path.with_name('metadata.json'))!=ref['metadata_sha256']:raise ValueError('Matched T2 reference changed')
        m=json.loads(path.with_name('metadata.json').read_text('utf-8'))
        if m['parent_recipe_hash']!=ref['recipe_sha256'] or m['prediction_sha256']!=sha(path):raise ValueError('Parent recipe mismatch')
        if m['contract']['dataset_sha256']!=p['dataset_sha256'] or m['contract']['kind']!='canonical_fixed_T2_seven_network_v1':raise ValueError('Wrong local comparison')
        shutil.copy2(path,dest/'predictions.npz');shutil.copy2(path.with_name('metadata.json'),dest/'metadata.json')
    save(ROOT/'BASELINE_IDENTITY.json',reference)
    save(ROOT/'SESSION.json',{'created_at':datetime.now().astimezone().isoformat(),'purpose':'Scratch tabular context learning plus feedback-driven structural search',
        'dataset_hash':p['dataset_sha256'],'official_training_source_hashes':p['source_hashes'],
        'no_test_data':True,'no_pretrained_checkpoint':True,'no_external_data':True,'no_rl':True,'no_competition_upload':True,
        'parent':'fold-local seven-network T2','old_development_partitions_reused':True,'old_sessions_unchanged':True})
    queue('R01',[
      {'id':'ICL_Global','family':'global','width':48,'context_size':32,'context_self_attention':True,'max_steps':1200},
      {'id':'ICL_Retrieval','family':'retrieval','width':48,'context_size':32,'context_self_attention':True,'max_steps':1200},
      {'id':'MLP_Control','family':'mlp','width':48,'max_steps':1200},
      {'id':'KNN_Control','family':'knn'},
    ],{'hypothesis':'Label-bearing FIT-row context may generalize better than an input-only small network.',
        'mechanisms':['global label context','retrieved label context','input-only control','nonlearned reference control'],
        'external_pretraining':False,'decision_after_results':'Review complete folds, curves and reference-label shuffle, then propose a different structure from evidence.',
        'Dream_RSI_scope':'Observed discovery tree and policy objects will be recorded; unseen branches have unknown utility, not simulated invented scores.',
        'RRSI_scope':'Edit history, source snapshots, bounded experiments and failure-based structural pivots; no fixed seed rotation labeled self research.'})
def queue(round_id,configs,reason):
    snapshot=ROOT/'snapshots'/round_id
    if snapshot.exists():raise FileExistsError('Immutable snapshot exists')
    snapshot.mkdir();files=['context_model.py','worker.py','test_context_model.py']
    for f in files:shutil.copy2(ROOT/f,snapshot/f)
    hashes={f:sha(snapshot/f) for f in files};reference=json.loads((ROOT/'BASELINE_IDENTITY.json').read_text('utf-8'))
    session=json.loads((ROOT/'SESSION.json').read_text('utf-8'))
    save(ROOT/'proposals'/f'{round_id}.json',{'round':round_id,'configs':configs,'causal_reason':reason,'source_hashes':hashes,
        'policy':{'order':[c['id'] for c in configs],'high_risk_reserved':['ICL_Global','ICL_Retrieval'],'failures_require_mechanism_change':True}})
    for c in configs:
        for ref in reference['references']:
            ident=f"{round_id}_{c['id']}_{ref['fold']}";job={'id':ident,'round':round_id,'root':str(ROOT),'snapshot':str(snapshot),
                'fold':ref['fold'],'seed':20261001,'config':c,'source_hashes':hashes,'dataset_hash':session['dataset_hash'],
                'parent_hash':ref['prediction_sha256'],'metadata_hash':ref['metadata_sha256'],'parent_recipe_hash':ref['recipe_sha256'],'max_seconds':1800}
            save(ROOT/'jobs'/f'{ident}.json',job)
    print(json.dumps({'queued_round':round_id,'jobs':len(configs)*3,'snapshot_hashes':hashes},indent=2),flush=True)
if __name__=='__main__':prepare()
