"""Copy and verify lawful historical inputs for a new finite research batch.

The original session is read-only. No public query dataset or receipt enters
this batch. Reused development folds are never described as fresh holdouts.
"""
from pathlib import Path
import hashlib, json, shutil
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / '20261001_until20'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', 'utf-8')

def copy_checked(src, dst, expected=None):
    if expected and sha(src) != expected:
        raise ValueError('Source identity changed: '+str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha(dst) != sha(src):
            raise ValueError('Existing isolated copy differs: '+str(dst))
    else:
        shutil.copyfile(src, dst)
    if sha(dst) != sha(src):
        raise ValueError('Copy differs')

def prepare():
    copy_checked(OLD/'data/dataset.npz', ROOT/'data/dataset.npz',
        'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841')
    copy_checked(OLD/'data/protocol.json', ROOT/'data/protocol.json',
        'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd')
    original_source = OLD/'parent_engine/w07/source/distribution.py'
    new_source = ROOT/'data/warm_experts/source/distribution.py'
    copy_checked(original_source, new_source)
    recipe = json.loads((OLD/'parent_engine/w07/W07_RECIPE.json').read_text('utf-8'))
    base = set(recipe['roles']['base6']); top = set(recipe['roles']['top16'])
    coefficients = {m.get('rebuilt_job'): (.15/7 if m['index'] in base else 0.) + (.5/16 if m['index'] in top else 0.)
                    for m in recipe['members'] if m.get('rebuilt_job')}
    protocol = json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    folds = []
    for fold in ('dev0', 'dev1', 'dev2'):
        src_dir = OLD/'data/parents_w07'/fold
        dst_dir = ROOT/'data/parents_w07'/fold
        meta = json.loads((src_dir/'metadata.json').read_text('utf-8'))
        copy_checked(src_dir/'predictions.npz', dst_dir/'predictions.npz', meta['prediction_sha256'])
        copy_checked(src_dir/'metadata.json', dst_dir/'metadata.json')
        if meta['contract']['dataset_sha256'] != sha(ROOT/'data/dataset.npz') or meta['contract']['protocol_sha256'] != sha(ROOT/'data/protocol.json'):
            raise ValueError('Parent data or protocol differs')
        if meta.get('full_training_weights_used') is not False:
            raise ValueError('Deployment weights prohibited for research parent')
        with np.load(dst_dir/'predictions.npz', allow_pickle=False) as z:
            indices = {k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
            if not np.array_equal(indices['train_idx'], protocol['splits'][fold]['train']) or not np.array_equal(indices['valid_idx'], protocol['splits'][fold]['valid']):
                raise ValueError('Protocol partition differs')
            if np.intersect1d(indices['train_idx'], indices['valid_idx']).size or np.intersect1d(indices['selection_train_idx'],indices['selection_valid_idx']).size:
                raise ValueError('Partition overlap')
        manifest = {}
        for stage, trace_name, fit_key, query_key in (
            ('selection','selection_valid','selection_train_idx','selection_valid_idx'),
            ('refit','outer_valid','train_idx','valid_idx')):
            trace = next(t for t in meta['fit_trace'] if t['stage'] == trace_name)
            entries = []
            for member in trace['detail']['outer_fit']['members']:
                if not np.array_equal(member['fit_idx'], indices[fit_key]) or np.intersect1d(member['fit_idx'],indices[query_key]).size:
                    raise ValueError('Warm member wrong fit or query contamination')
                identity = member['identity'][:24]
                source_dir = OLD/'cache/w07_members'/identity
                target_dir = ROOT/'data/warm_experts/weights'/identity
                copy_checked(source_dir/'weights.pt', target_dir/'weights.pt', member['weights_sha256'])
                copy_checked(source_dir/'MODEL.json', target_dir/'MODEL.json')
                wm = json.loads((target_dir/'MODEL.json').read_text('utf-8'))
                if wm['source_sha256'] != sha(new_source) or wm.get('evaluation_labels_used') is not False or not np.array_equal(wm['fit_idx'],indices[fit_key]):
                    raise ValueError('Warm metadata invalid')
                entries.append(dict(member_id=member['job']['id'], checkpoint_path=str(target_dir/'weights.pt'),
                    checkpoint_sha256=sha(target_dir/'weights.pt'), metadata_path=str(target_dir/'MODEL.json'),
                    metadata_sha256=sha(target_dir/'MODEL.json'), source_path=str(new_source),
                    source_sha256=sha(new_source), coefficient=coefficients[member['job']['id']]))
            if len(entries) != 13:
                raise ValueError('Expected all 13 pool expert bodies')
            manifest[stage] = dict(entries=entries, fit_idx=indices[fit_key].tolist(),query_idx=indices[query_key].tolist())
        save(ROOT/'data/warm_experts'/fold/'manifest.json', manifest)
        folds.append(dict(id=fold, parent_recipe_hash=meta['parent_recipe_hash'],
            selection_expert_count=len(manifest['selection']['entries']),refit_expert_count=len(manifest['refit']['entries']),
            parent_prediction_sha256=sha(dst_dir/'predictions.npz'),warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'),
            warm_fit_query_disjoint=True,all_warm_bodies_from_current_fit_only=True))
    result = dict(status='prepared',dataset_sha256=sha(ROOT/'data/dataset.npz'),
        protocol_sha256=sha(ROOT/'data/protocol.json'),folds=folds,
        public_test_dataset_copied=False,official_scores_not_training_inputs=True,
        reused_historical_dev_folds=True,old_session_modified=False)
    save(ROOT/'INPUT_AUDIT.json',result)
    return result

if __name__ == '__main__':
    print(json.dumps(prepare(),ensure_ascii=False))
