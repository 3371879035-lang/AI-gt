from pathlib import Path
import hashlib,json,os,platform,sys
root=Path(r'research/overnight_20260929/pc_next/snapshots/parent_t2_20260929_1')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
files=[]
for p in sorted(root.rglob('*')):
    if p.is_file(): files.append({'path':str(p.relative_to(root)).replace('\\','/'),'sha256':sha(p),'bytes':p.stat().st_size})
manifest={'snapshot_id':'parent_t2_20260929_1','purpose':'immutable parent for PC-Attention, PC2 and state-space experiments','parent':'T2_6seed_ProductTime','official_score_training_forbidden':True,'test_labels_used':False,'runtime':{'python':sys.version,'platform':platform.platform(),'cwd':os.getcwd(),'PYTHONHASHSEED':os.environ.get('PYTHONHASHSEED')},'files':files}
(root/'snapshot_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'snapshot_id':manifest['snapshot_id'],'file_count':len(files),'manifest':str(root/'snapshot_manifest.json')},ensure_ascii=False))
