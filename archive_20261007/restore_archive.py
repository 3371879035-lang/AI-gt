"""Restore immutable archive paths into a NEW output folder; never overwrite old research."""
import argparse,hashlib,json,zipfile,os
from pathlib import Path,PurePosixPath
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while data:=f.read(4*1024*1024):h.update(data)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--assets',type=Path,required=True)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--root',action='append')
    ap.add_argument('--path',help='Exact relative file within selected root')
    ap.add_argument('--verify-assets',action='store_true')
    a=ap.parse_args()
    receipt=a.assets/'LOCAL_BACKUP_VERIFIED.json'
    if receipt.exists():
        for entry in json.loads(receipt.read_text(encoding='utf-8'))['assets']:
            p=a.assets/entry['name']
            if not p.is_file():
                if a.verify_assets:raise FileNotFoundError(p)
                continue
            if a.verify_assets or entry['name']=='steel_snapshot_index.zip':
                assert p.stat().st_size==entry['bytes'] and digest(p)==entry['sha256'],p
    with zipfile.ZipFile(a.assets/'steel_snapshot_index.zip') as idx:
        m=json.loads(idx.read('MANIFEST.json')); records=[json.loads(x) for x in idx.read('SNAPSHOT_FILES.jsonl').decode('utf-8').splitlines()]
    if not a.output:
        assert a.verify_assets
        print('ASSET_HASH_VERIFICATION_PASSED');return
    assert not a.output.exists(), 'Use a new output path; restoration never overwrites existing files'
    records=[r for r in records if (not a.root or r['root'] in a.root) and (not a.path or r['relative']==a.path)]
    assert records,'No matching files'
    a.output.mkdir(parents=True)
    opened={};n=0
    try:
        for r in records:
            rel=PurePosixPath(r['relative'])
            assert not rel.is_absolute() and '..' not in rel.parts and ':' not in r['relative']
            out=a.output/r['root']/Path(*rel.parts)
            full=os.path.abspath(out)
            # Windows extended paths retain deep original names without MAX_PATH truncation.
            if os.name=='nt':full='\\\\?\\'+full
            out=Path(full);out.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256();size=0
            with out.open('xb') as f:
                for ch in m['files'][r['sha256']]['chunks']:
                    obj=m['objects'][ch];az=opened.get(obj['asset'])
                    if az is None:az=opened[obj['asset']]=zipfile.ZipFile(a.assets/obj['asset'])
                    data=az.read(obj['member']);assert hashlib.sha256(data).hexdigest()==ch
                    f.write(data);h.update(data);size+=len(data)
            assert size==r['bytes'] and h.hexdigest()==r['sha256'],r
            os.utime(out,ns=(r['mtime_ns'],r['mtime_ns']))
            n+=1
    finally:
        for az in opened.values():az.close()
    print(json.dumps({'restored_files':n,'all_sha256_verified':True,'output':str(a.output)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
