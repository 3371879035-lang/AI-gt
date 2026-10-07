"""Verify copied dataset/protocol/parent identities without numerical imports."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]

def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest=read(ROOT/'evidence/INPUT_AND_HISTORY_MANIFEST.json')
    for item in manifest['copied_inputs']:
        destination=Path(item['destination'])
        if not destination.is_relative_to(ROOT) or sha(destination)!=item['sha256']:
            raise ValueError('Frozen input hash/path mismatch')
    data=ROOT/'assets/frozen_inputs/data'
    protocol=read(data/'protocol.json')
    if sha(data/'dataset.npz')!=protocol['dataset_sha256']: raise ValueError('Protocol/dataset mismatch')
    checks=[]
    prior=next(x for x in manifest['historical_sources'] if Path(x['path']).name=='LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
    if sha(Path(prior['path']))!=prior['sha256']: raise ValueError('Prior lineage audit changed')
    lineage=read(Path(prior['path']))
    if lineage.get('status')!='ROOT_METADATA_BOUNDARY_VERIFIED' or lineage.get('failed'):
        raise ValueError('Prior lineage audit was not valid')
    for fold in ('dev0','dev1'):
        directory=data/'parents_w07'/fold
        meta=read(directory/'metadata.json')
        if meta['full_training_weights_used'] is not False: raise ValueError('Deployment teacher used for validation')
        contract=meta['contract']
        if contract['protocol_sha256']!=sha(data/'protocol.json') or contract['dataset_sha256']!=sha(data/'dataset.npz'):
            raise ValueError('Parent contract/data mismatch')
        fit=set(contract['train_idx']); query=set(contract['valid_idx'])
        if fit&query: raise ValueError('Parent outer split overlap')
        checks.append({'fold':fold,'fit_rows':len(fit),'query_rows':len(query),
                       'parent_recipe_hash':meta['parent_recipe_hash'],
                       'metadata_sha256':sha(directory/'metadata.json'),
                       'predictions_sha256':sha(directory/'predictions.npz'),
                       'deployment_weights_for_validation':False})
    result={'status':'COPIED_DATA_PROTOCOL_AND_PARENT_CONTRACT_IDENTITY_PASS',
            'time_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,
            'full_teacher_lineage_reaudit':False,
            'prior_lineage_review_read_only':prior,
            'worker_capsule_review_required':True,
            'numerical_imports':0,'new_fits':0,'targets_decoded':0,'new_independent_holdout':False}
    (ROOT/'reviews/INPUT_IDENTITY_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__': main()
