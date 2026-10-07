import os,json,hashlib,zipfile,time,subprocess,collections,concurrent.futures,shutil,email.parser
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOTS={('AI+钢铁'+(str(i) if i else '')):Path('D:/AI+钢铁'+(str(i) if i else '')) for i in range(6)}
summary=json.loads((BASE/'INVENTORY_SUMMARY.json').read_text(encoding='utf-8'))
records=[json.loads(x) for x in (BASE/'FILE_INVENTORY.jsonl').open(encoding='utf-8')]
archive=BASE/'assets'; archive.mkdir(exist_ok=True)
venvs=[Path(x) for x in summary['venvs']]
vendor=[Path(r'D:\AI+钢铁\research\gpu_transition_20261003\xpu_packages'),Path(r'D:\AI+钢铁2\research\20261003_gpu_probe\deps')]
def inside(p,root): return p==root or root in p.parents
omissions=[]; selected=[]
for r in records:
    p=ROOTS[r['root']]/r['relative']; parts=Path(r['relative']).parts
    reason=next((str(v) for v in venvs+vendor if inside(p,v)),None)
    if reason: reason='reinstallable_environment:'+reason
    elif '.git' in parts: reason='git_internals_replaced_by_bundles; primary_git_retained_locally'
    elif '__pycache__' in parts or '.pytest_cache' in parts or Path(r['relative']).suffix.lower() in ('.pyc','.pyo'): reason='disposable_python_cache'
    if reason: omissions.append({**r,'reason':reason})
    else: selected.append(r)
env_export=BASE/'environment_records'; env_export.mkdir(exist_ok=True)
env_records=[]
for i,v in enumerate(venvs+vendor):
    packages=[]
    for f in v.rglob('METADATA'):
        if '.dist-info' not in str(f): continue
        m=email.parser.Parser().parsestr(f.read_text(encoding='utf-8',errors='replace'))
        if m.get('Name') and m.get('Version'): packages.append((m['Name'],m['Version']))
    name=f'environment_{i:02d}'
    (env_export/(name+'_requirements.txt')).write_text(''.join(f'{n}=={ver}\n' for n,ver in sorted(set(packages))),encoding='utf-8')
    cfg=(v/'pyvenv.cfg').read_text(encoding='utf-8') if (v/'pyvenv.cfg').exists() else None
    env_records.append({'id':name,'original_path':str(v),'pyvenv_cfg':cfg,'packages':sorted(set(packages)),'recovery_note':'Reinstall dependencies. CUDA/XPU third-party binary probes are not research model parameters.'})
(env_export/'ENVIRONMENTS.json').write_text(json.dumps(env_records,ensure_ascii=False,indent=2),encoding='utf-8')
gitdir=BASE/'git_history';gitdir.mkdir(exist_ok=True)
bundles=[]
for i,info in enumerate(summary['git']):
    p=gitdir/f'repository_{i:02d}.bundle'
    if not p.exists():
        cmd=['git','-C',info['path'],'bundle','create',str(p),'--branches','--tags','--remotes']
        r=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace')
        if r.returncode: raise RuntimeError(r.stderr)
    r=subprocess.run(['git','-C',info['path'],'bundle','verify',str(p)],capture_output=True,text=True,encoding='utf-8',errors='replace')
    if r.returncode: raise RuntimeError(r.stderr)
    bundles.append({'id':f'repository_{i:02d}','bundle':p.name,'original_path':info['path'],'branch':info['branch'],'remote':info['remote'],'refs':info['refs'],'tracked_status':info['tracked_status'],'verify_passed':True,'verify_stdout':r.stdout,'verify_stderr':r.stderr})
    print('bundle verified',i,p.stat().st_size,flush=True)
(gitdir/'GIT_REPOSITORIES.json').write_text(json.dumps(bundles,ensure_ascii=False,indent=2),encoding='utf-8')
for category,folder in [('__environments__',env_export),('__git_history__',gitdir)]:
    ROOTS[category]=folder
    for p in folder.iterdir():
        st=p.stat();selected.append({'root':category,'relative':p.name,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
def sha_file(r):
    p=ROOTS[r['root']]/r['relative']; a=p.stat();h=hashlib.sha256()
    with p.open('rb') as f:
        while data:=f.read(4*1024*1024):h.update(data)
    b=p.stat()
    if a.st_size!=r['bytes'] or a.st_size!=b.st_size or a.st_mtime_ns!=b.st_mtime_ns: raise RuntimeError('File changed during snapshot: '+str(p))
    return {**r,'sha256':h.hexdigest()}
hashed=[];t=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    for i,r in enumerate(pool.map(sha_file,selected)):
        hashed.append(r)
        if i and i%20000==0:print('hashed',i,'of',len(selected),flush=True)
unique={}
for r in hashed:unique.setdefault(r['sha256'],r)
print('hash complete',len(hashed),'unique',len(unique),'unique bytes',sum(r['bytes'] for r in unique.values()),'seconds',round(time.time()-t,1),flush=True)
(BASE/'SNAPSHOT_FILES.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in hashed),encoding='utf-8')
(BASE/'OMITTED_REINSTALLABLE.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in omissions),encoding='utf-8')
CHUNK=64*1024*1024; PART=384*1024*1024
files={};objects={};z=None;part=0
def new_part():
    global z,part
    if z:z.close()
    part+=1; z=zipfile.ZipFile(archive/f'steel_objects_{part:03d}.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True)
new_part()
for i,(sha,r) in enumerate(unique.items()):
    p=ROOTS[r['root']]/r['relative'];parts=[];whole=hashlib.sha256()
    with p.open('rb') as f:
        while data:=f.read(CHUNK):
            whole.update(data);ch=hashlib.sha256(data).hexdigest();parts.append(ch)
            if ch not in objects:
                if z.fp.tell()>=PART:new_part()
                name='objects/'+ch
                z.writestr(name,data)
                objects[ch]={'asset':Path(z.filename).name,'member':name,'bytes':len(data)}
    if whole.hexdigest()!=sha:raise RuntimeError('Source changed while packing: '+str(p))
    files[sha]={'bytes':r['bytes'],'chunks':parts}
    if i and i%10000==0:print('packed',i,'of',len(unique),'parts',part,flush=True)
z.close()
manifest={'format':'steel-content-addressed-v1','created_unix':time.time(),'roots':['AI+钢铁'+(str(i) if i else '') for i in range(6)],'snapshot_files':len(hashed),'unique_files':len(unique),'logical_bytes':sum(r['bytes'] for r in hashed),'unique_bytes':sum(r['bytes'] for r in unique.values()),'files':files,'objects':objects,'excluded_count':len(omissions),'excluded_bytes':sum(r['bytes'] for r in omissions),'git_recovery':'Bundle retains all named branches/tags/remotes, tracked dirty files are in file snapshot; primary .git remains locally including Codex checkpoints. Reinstall environments from exported requirements.'}
with zipfile.ZipFile(archive/'steel_snapshot_index.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as idx:
    idx.writestr('MANIFEST.json',json.dumps(manifest,ensure_ascii=False))
    idx.write(BASE/'SNAPSHOT_FILES.jsonl','SNAPSHOT_FILES.jsonl')
    idx.write(BASE/'OMITTED_REINSTALLABLE.jsonl','OMITTED_REINSTALLABLE.jsonl')
    idx.write(BASE/'INVENTORY_SUMMARY.json','INVENTORY_SUMMARY.json')
    idx.write(BASE/'FILE_INVENTORY.jsonl','FILE_INVENTORY.jsonl')
verified=0
for asset in sorted(archive.glob('steel_objects_*.zip')):
    with zipfile.ZipFile(asset) as az:
        for item in az.infolist():
            h=hashlib.sha256()
            with az.open(item) as f:
                while data:=f.read(4*1024*1024):h.update(data)
            assert h.hexdigest()==item.filename.split('/')[-1]
            verified+=1
    print('local backup verified',asset.name,asset.stat().st_size,flush=True)
assert verified==len(objects)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while data:=f.read(4*1024*1024):h.update(data)
    return h.hexdigest()
assets=[{'name':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(archive.glob('*.zip'))]
assert all(a['bytes']<2*1024**3 for a in assets)
result={'passed':True,'snapshot_files':len(hashed),'unique_files':len(unique),'objects':verified,'snapshot_logical_GiB':manifest['logical_bytes']/2**30,'snapshot_unique_GiB':manifest['unique_bytes']/2**30,'archive_GiB':sum(a['bytes'] for a in assets)/2**30,'excluded_GiB':manifest['excluded_bytes']/2**30,'assets':assets,'original_roots_bytes':{k:v['bytes'] for k,v in summary['roots'].items()}}
(BASE/'LOCAL_BACKUP_VERIFIED.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='assets'},ensure_ascii=False,indent=2),flush=True)
