from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parent/'snapshots'/'research_parent_nested_20260930_1'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')

manifest_path=ROOT/'manifest.json'
original=manifest_path.read_bytes()
archive=ROOT/'manifest_before_seal.json'
if archive.exists(): raise RuntimeError('Already sealed; refuse mutable overwrite')
archive.write_bytes(original)
m=json.loads(original)
protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
m['folds']=[{'name':f'fold{f["outer_id"]}',
             'path':f'nested/fold{f["outer_id"]}/data.npz',
             'inner_receipts':[{'inner_fold':r['inner_id'],'train_idx':r['train_global'],'valid_idx':r['valid_global']} for r in f['inner']]}
            for f in protocol['folds']]
m['sealed_note']='Exclude stdout/stderr/build logs and Python bytecode caches because they are operational outputs, not immutable inputs. Array NPZ files remain unchanged. Raw pre-seal manifest preserved.'
m['artifacts']={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(ROOT.rglob('*'))
    if p.is_file() and p.name not in {'manifest.json','manifest_before_seal.json'}
    and p.suffix.lower() not in {'.log','.pyc'} and '__pycache__' not in p.parts and 'tmp' not in p.parts}
m['recipe_sha256']={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted((ROOT/'recipe').glob('*')) if p.is_file() and p.suffix!='.pyc'}
m['source_data_sha256']={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted((ROOT/'data').glob('*')) if p.is_file()}
dump(manifest_path,m)
assert all(sha(ROOT/k)==v for k,v in m['artifacts'].items())
print(json.dumps({'manifest_sha256':sha(manifest_path),'artifacts':len(m['artifacts']),'status':m['status']}))
