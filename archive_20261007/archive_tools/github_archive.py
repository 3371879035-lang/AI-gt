"""Upload private GitHub Release assets and verify GitHub-computed SHA256 before cleanup."""
import os,json,hashlib,subprocess,time,argparse,concurrent.futures
from pathlib import Path
import requests
BASE=Path(__file__).resolve().parent
REPO='3371879035-lang/AI-gt';TAG='archive-round2-20261007';API='https://api.github.com'
def token():
    env=os.environ.copy();env.update(GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='Never')
    r=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,env=env,timeout=30)
    values=dict(x.split('=',1) for x in r.stdout.splitlines() if '=' in x)
    assert values.get('password'),'GitHub authentication is required'
    return values['password']
def session():
    s=requests.Session();s.headers.update(Authorization='Bearer '+token(),Accept='application/vnd.github+json',**{'User-Agent':'SteelPrivateArchive','X-GitHub-Api-Version':'2022-11-28'});return s
def check(r):
    if not r.ok:raise RuntimeError(f'GitHub HTTP {r.status_code}: '+r.text[:400])
    return r.json()
def sha_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while data:=f.read(4*1024*1024):h.update(data)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--publish',action='store_true');a=ap.parse_args()
    s=session();info=check(s.get(API+'/repos/'+REPO,timeout=30));assert info['private'] and info['permissions']['push']
    releases=check(s.get(API+'/repos/'+REPO+'/releases?per_page=100',timeout=30))
    release=next((x for x in releases if x['tag_name']==TAG),None)
    if release is None:
        release=check(s.post(API+'/repos/'+REPO+'/releases',json={'tag_name':TAG,'target_commitish':'codex/archive-round2-20261007','name':'复赛六目录归档与决赛起点 · 2026-10-07','draft':True,'prerelease':False,'body':'六个本地研究目录的按内容去重备份。源码与索引见 codex/archive-round2-20261007 分支。模型、原始数据、失败实验和复现证据保存在分卷对象包，路径映射在 steel_snapshot_index.zip。依赖安装目录和 Python 缓存不打包，版本记录及 Git 分支历史另存。最终复赛材料另附独立 ZIP；请使用 restore_archive.py 恢复到新目录。'},timeout=30))
    (BASE/'RELEASE.json').write_text(json.dumps({k:release[k] for k in ('id','html_url','tag_name','draft')},ensure_ascii=False,indent=2),encoding='utf-8')
    receipt=json.loads((BASE/'LOCAL_BACKUP_VERIFIED.json').read_text(encoding='utf-8'))
    items=[{**r,'path':str(BASE/'assets'/r['name'])} for r in receipt['assets']]
    for name in ['LOCAL_BACKUP_VERIFIED.json','restore_archive.py','download_archive.py','ARCHIVE_README.md','round2_submission_96.5146.zip']:
        p=BASE/'assets'/name
        if p.is_file() and name not in {x['name'] for x in items}:items.append({'name':name,'path':str(p),'bytes':p.stat().st_size,'sha256':sha_file(p)})
    existing=check(s.get(API+f'/repos/{REPO}/releases/{release["id"]}/assets?per_page=100',timeout=30));by_name={x['name']:x for x in existing}
    results=[]
    def upload(item):
        ss=session();asset=by_name.get(item['name']);p=Path(item['path']);expected='sha256:'+item['sha256']
        if asset is not None:
            assert asset['size']==item['bytes'] and asset.get('digest')==expected,'Existing asset differs; never replace automatically: '+item['name']
        else:
            for attempt in range(4):
                try:
                    with p.open('rb') as f:
                        rr=ss.post(release['upload_url'].split('{')[0],params={'name':item['name']},data=f,headers={'Content-Type':'application/octet-stream','Content-Length':str(item['bytes'])},timeout=(30,900))
                    asset=check(rr);break
                except Exception:
                    # Recover unknown outcome by reading assets before any retry.
                    candidates=check(ss.get(API+f'/repos/{REPO}/releases/{release["id"]}/assets?per_page=100',timeout=30))
                    asset=next((x for x in candidates if x['name']==item['name'] and x.get('digest')==expected and x['size']==item['bytes']),None)
                    if asset:break
                    if attempt==3:raise
                    time.sleep(3)
        assert asset['state']=='uploaded' and asset['size']==item['bytes']
        if asset.get('digest')!=expected:
            # If a server digest is unavailable, stream a complete independent download.
            rr=ss.get(asset['url'],headers={'Accept':'application/octet-stream'},stream=True,timeout=(30,900));rr.raise_for_status();h=hashlib.sha256();size=0
            for data in rr.iter_content(4*1024*1024):h.update(data);size+=len(data)
            assert size==item['bytes'] and h.hexdigest()==item['sha256'];method='full_download_sha256'
        else:method='github_server_sha256'
        result={**item,'asset_id':asset['id'],'api_url':asset['url'],'browser_download_url':asset['browser_download_url'],'remote_digest':asset.get('digest'),'verification':method,'verified':True}
        print('uploaded and verified',item['name'],round(item['bytes']/2**20,1),'MiB',flush=True)
        return result
    # Two upload streams keep transfer time down without using extra model/API calls.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for r in pool.map(upload,items):
            results.append(r)
            (BASE/'REMOTE_UPLOAD_PROGRESS.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    assert len(results)==len(items) and all(x['verified'] for x in results)
    verified={'passed':True,'repo_private':True,'release_url':f'https://github.com/{REPO}/releases/tag/{TAG}','release_id':release['id'],'tag':TAG,'assets':results,'total_remote_bytes':sum(x['bytes'] for x in results),'all_remote_sha256_verified':True,'verified_unix':time.time()}
    (BASE/'REMOTE_BACKUP_VERIFIED.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2),encoding='utf-8')
    if a.publish:
        pub=check(s.patch(API+f'/repos/{REPO}/releases/{release["id"]}',json={'draft':False},timeout=30));assert not pub['draft']
        (BASE/'RELEASE.json').write_text(json.dumps({k:pub[k] for k in ('id','html_url','tag_name','draft')},ensure_ascii=False,indent=2),encoding='utf-8')
        verified['release_published']=True
        (BASE/'REMOTE_BACKUP_VERIFIED.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2),encoding='utf-8')
        print('RELEASE_PUBLISHED',pub['html_url'],flush=True)
    print('REMOTE_BACKUP_VERIFIED',len(results),flush=True)
if __name__=='__main__':main()
