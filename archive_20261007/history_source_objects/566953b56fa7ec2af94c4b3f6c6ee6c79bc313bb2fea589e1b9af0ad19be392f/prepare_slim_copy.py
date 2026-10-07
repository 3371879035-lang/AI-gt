from pathlib import Path
import zipfile,hashlib,json,shutil,time
BASE=Path(r'D:\AI+钢铁5\材料精简_20261007')
SRC=Path(r'D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-作品材料.zip')
ORIG=Path(r'D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵')
EXPECTED='7cc3153daa263c84edb8307b8f2e25023c8b3e905558c55306a76c37408ccb4a'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SRC)==EXPECTED,'Source ZIP changed'
stamp=time.strftime('%Y%m%d_%H%M%S',time.gmtime())+'UTC'
ROOT=BASE/('执行_'+stamp)
ROOT.mkdir(exist_ok=False)
for name in ('backup','candidate','evidence','logs','guard'): (ROOT/name).mkdir()
backup=ROOT/'backup'/SRC.name
shutil.copy2(SRC,backup)
assert sha(backup)==EXPECTED
entries={}
with zipfile.ZipFile(backup) as z:
    for info in z.infolist():
        if info.is_dir(): continue
        q=Path(info.filename)
        target=(ROOT/'candidate'/q).resolve()
        assert target.is_relative_to((ROOT/'candidate').resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        data=z.read(info);target.write_bytes(data)
        rel='/'.join(q.parts[1:])
        entries[rel]={'sha256':hashlib.sha256(data).hexdigest(),'size':len(data)}
actual={f.relative_to(ORIG).as_posix():{'sha256':sha(f),'size':f.stat().st_size} for f in ORIG.rglob('*') if f.is_file()}
assert actual==entries, 'Original extracted folder differs from submitted ZIP'
packages=list((ROOT/'candidate').iterdir());assert len(packages)==1
state={'root':str(ROOT),'original_zip':str(SRC),'original_package':str(ORIG),'original_sha256':EXPECTED,
       'backup_zip':str(backup),'package':str(packages[0]),'code':str(packages[0]/'AIC-2026-53177580-代码工程'),
       'initial_file_count':len(entries),'created_utc_epoch':time.time(),'original_files':entries}
(ROOT/'evidence'/'pre_slim_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
(BASE/'ACTIVE_SLIM_RUN.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in state.items() if k!='original_files'},ensure_ascii=False))

