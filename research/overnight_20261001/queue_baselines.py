"""Queue exact W07b validation references under the same resource supervisor."""
import json,hashlib,shutil
from pathlib import Path
import baseline_protocol as b
from runner import ROOT,sha,save,now,read
from datetime import datetime
def queue():
    if now()>=datetime.fromisoformat(read(ROOT/'SETTINGS.json')['no_new_training_after']):raise RuntimeError('New fits closed')
    files={n:sha(ROOT/n) for n in ('worker.py','baseline_worker.py','baseline_protocol.py')}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();dest=ROOT/'snapshots'/digest[:20];dest.mkdir(parents=True,exist_ok=True)
    for n,h in files.items():
        if not (dest/n).exists():shutil.copyfile(ROOT/n,dest/n)
        assert sha(dest/n)==h
    created=[]
    for fold in ('dev0','dev1','dev2'):
        jid='W07b_baseline_'+fold;p=ROOT/'jobs'/f'{jid}.json'
        if p.exists():continue
        save(p,{'kind':'baseline','job_id':jid,'root':str(ROOT),'fold':fold,'source_dir':str(dest),'source_files':files,'source_hash':digest,
            'dataset_hash':sha(ROOT/'data/dataset.npz'),'protocol_hash':sha(ROOT/'data/protocol.json'),
            'baseline_contract_hash':b.fingerprint(b.source_contract('w07b')),'parent_recipe_hash':b.recipe_hash('w07b'),
            'priority':10,'tags':['baseline'],'observed_history_ids':[],'created_at':now().isoformat(),'estimated_cost_seconds':1500.,
            'not_a_new_learning_mechanism':True,'claims_scope':'LOCAL ONLY; W07b own fold-internal OOF calibration rebuilt'})
        created.append(jid)
    print(json.dumps({'queued':created,'source_hash':digest},ensure_ascii=False))
if __name__=='__main__':queue()
