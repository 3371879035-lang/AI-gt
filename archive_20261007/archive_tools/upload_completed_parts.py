"""Overlap upload of CLOSED immutable parts with packing. No local cleanup is allowed here."""
import json,time,zipfile,concurrent.futures
from pathlib import Path
from github_archive import session,check,sha_file,BASE,API,REPO,TAG
s=session();repo=check(s.get(API+'/repos/'+REPO,timeout=30));assert repo['private'] and repo['permissions']['push']
releases=check(s.get(API+'/repos/'+REPO+'/releases?per_page=100',timeout=30));release=next((r for r in releases if r['tag_name']==TAG),None)
if release is None:
    release=check(s.post(API+'/repos/'+REPO+'/releases',json={'tag_name':TAG,'target_commitish':'codex/archive-round2-20261007','name':'复赛六目录归档与决赛起点 · 2026-10-07','draft':True,'prerelease':False,'body':'源码与索引见 codex/archive-round2-20261007 分支。完整模型、数据、失败实验、日志与路径快照保存在分卷对象包，使用 steel_snapshot_index.zip 与 restore_archive.py 恢复。上传及哈希验证完成后发布；未通过核验不删除原件。'},timeout=30))
(BASE/'RELEASE.json').write_text(json.dumps({k:release[k] for k in ('id','html_url','tag_name','draft')},ensure_ascii=False,indent=2),encoding='utf-8')
existing=check(s.get(API+f'/repos/{REPO}/releases/{release["id"]}/assets?per_page=100',timeout=60));by_name={x['name']:x for x in existing}

def recover_failed_starter(ss,asset,p,digest,size):
    # This private draft was created by this archive job. A failed upload can
    # reserve the name as "starter"; retries otherwise get HTTP 422 forever.
    # Never remove a completed asset or an unexpected same-name object.
    assert release['id']==405811557 and p.name.startswith('steel_objects_')
    assert asset['state']=='starter' and not asset.get('digest') and asset['size'] in (0,size)
    with zipfile.ZipFile(p) as z:
        assert all(i.filename.startswith('objects/') for i in z.infolist())
    record={'name':p.name,'failed_asset_id':asset['id'],'failed_state':asset['state'],'local_sha256':digest,'local_bytes':size,'at_unix':time.time(),'action':'remove only own failed incomplete upload reservation before retry'}
    rr=ss.delete(API+f'/repos/{REPO}/releases/assets/{asset["id"]}',timeout=60)
    assert rr.status_code==204
    with (BASE/'INCOMPLETE_UPLOAD_RECOVERY.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps(record,ensure_ascii=False)+'\n')
    print('INCOMPLETE_UPLOAD_RECOVERED',p.name,asset['id'],flush=True)
def upload(p):
    digest=sha_file(p);size=p.stat().st_size;expected='sha256:'+digest;ss=session();asset=by_name.get(p.name)
    if asset is not None and asset['state']=='starter':
        recover_failed_starter(ss,asset,p,digest,size);asset=None
    if asset is None:
        for attempt in range(6):
            try:
                with p.open('rb') as f:r=ss.post(release['upload_url'].split('{')[0],params={'name':p.name},data=f,headers={'Content-Type':'application/octet-stream','Content-Length':str(size)},timeout=(180,900))
                asset=check(r);break
            except Exception as error:
                current=check(ss.get(API+f'/repos/{REPO}/releases/{release["id"]}/assets?per_page=100',timeout=60))
                asset=next((x for x in current if x['name']==p.name),None)
                if asset and asset['state']=='uploaded':
                    assert asset.get('digest')==expected and asset['size']==size,'Unexpected completed same-name asset; refuse replacement: '+p.name
                    break
                if asset and asset['state']=='starter':recover_failed_starter(ss,asset,p,digest,size);asset=None
                print('UPLOAD_RETRY',p.name,attempt+1,type(error).__name__,flush=True)
                if attempt==5:raise
                time.sleep(min(5*(attempt+1),20))
    assert asset['state']=='uploaded' and asset['size']==size and asset.get('digest')==expected,p.name
    result={'name':p.name,'bytes':size,'sha256':digest,'asset_id':asset['id'],'server_digest':asset['digest'],'verified':True}
    print('EARLY_REMOTE_SHA256_VERIFIED',p.name,round(size/2**20,1),'MiB',flush=True);return result
pending={};scheduled=set();results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    while True:
        for f in list(pending):
            if f.done():
                results.append(f.result());pending.pop(f)
                (BASE/'EARLY_UPLOAD_PROGRESS.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        if len(pending)<2:
            present=sorted((BASE/'assets').glob('steel_objects_*.zip'))
            last_number=max([int(p.stem.rsplit('_',1)[1]) for p in present] or [0])
            locally_complete=(BASE/'LOCAL_BACKUP_VERIFIED.json').exists()
            for p in present:
                if p.name in scheduled:continue
                # zipfile may see an embedded input ZIP's EOCD inside an OPEN outer ZIP.
                # Only the next part's existence proves this writer closed the prior part.
                if int(p.stem.rsplit('_',1)[1])>=last_number and not locally_complete:continue
                try:
                    with zipfile.ZipFile(p) as z:
                        assert all(i.filename.startswith('objects/') for i in z.infolist())
                except (zipfile.BadZipFile,OSError):continue
                scheduled.add(p.name);pending[pool.submit(upload,p)]=p.name
                if len(pending)>=2:break
        finished=(BASE/'LOCAL_BACKUP_VERIFIED.json').exists()
        if finished:
            needed={p.name for p in (BASE/'assets').glob('steel_objects_*.zip')}
            if needed.issubset(scheduled) and not pending:break
        time.sleep(5)
print('EARLY_UPLOAD_COMPLETE',len(results),flush=True)
