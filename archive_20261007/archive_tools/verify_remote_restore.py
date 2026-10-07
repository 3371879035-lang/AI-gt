"""Read back the index and needed object parts from GitHub, restore actual submission, verify content."""
import json,hashlib,zipfile,subprocess,shutil,time
from pathlib import Path
from github_archive import session,check,sha_file
BASE=Path(__file__).resolve().parent
remote=json.loads((BASE/'REMOTE_BACKUP_VERIFIED.json').read_text(encoding='utf-8'));assert remote['passed']
assets={x['name']:x for x in remote['assets']};s=session()
test=BASE/'remote_restore_test';assert not test.exists();(test/'assets').mkdir(parents=True)
downloaded=[]
def download(name):
    entry=assets[name];out=test/'assets'/name
    r=s.get(entry['api_url'],headers={'Accept':'application/octet-stream'},stream=True,timeout=(30,900));r.raise_for_status();h=hashlib.sha256();size=0
    with out.open('xb') as f:
        for data in r.iter_content(4*1024*1024):f.write(data);h.update(data);size+=len(data)
    assert size==entry['bytes'] and h.hexdigest()==entry['sha256']
    downloaded.append({'name':name,'sha256':h.hexdigest(),'bytes':size});print('GitHub readback verified',name,round(size/2**20,1),'MiB',flush=True)
    return out
idx=download('steel_snapshot_index.zip')
with zipfile.ZipFile(idx) as z:
    m=json.loads(z.read('MANIFEST.json'));records=[json.loads(line) for line in z.read('SNAPSHOT_FILES.jsonl').decode('utf-8').splitlines()]
rel='复赛提交文档/AIC-2026-53177580-求放过-复赛-张一涵-作品材料.zip'
r=next(x for x in records if x['root']=='AI+钢铁5' and x['relative']==rel)
needed={m['objects'][ch]['asset'] for ch in m['files'][r['sha256']]['chunks']}
for name in sorted(needed):download(name)
shutil.copy2(BASE/'LOCAL_BACKUP_VERIFIED.json',test/'assets/LOCAL_BACKUP_VERIFIED.json')
cmd=[r'D:\python\python.exe','-X','utf8','-B',str(BASE/'restore_archive.py'),'--assets',str(test/'assets'),'--root','AI+钢铁5','--path',rel,'--output',str(test/'restored')]
result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace');print(result.stdout,flush=True);assert result.returncode==0,result.stderr
restored=test/'restored/AI+钢铁5'/rel
assert sha_file(restored)=='eca9ffc1d54246a8bfa2e85e3fd36f74fab06bc62e2043ed06345b83aacf86d3'
team='AIC-2026-53177580-求放过-复赛-张一涵'
with zipfile.ZipFile(restored) as z:
    assert z.testzip() is None
    csv=z.read(team+'/AIC-2026-53177580-赛题结果文档/result.csv');assert hashlib.sha256(csv).hexdigest()=='bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
proof={'passed':True,'source':'independent_download_from_private_github_release','downloaded_assets':downloaded,'restored_submission_sha256':sha_file(restored),'result_csv_sha256':hashlib.sha256(csv).hexdigest(),'restored_zip_crc_passed':True,'verified_unix':time.time()}
(BASE/'REMOTE_RESTORE_VERIFIED.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print('REMOTE_RESTORE_VERIFIED',flush=True)
