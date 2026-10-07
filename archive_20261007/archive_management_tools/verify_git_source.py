import subprocess,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent;repo=BASE/'publication';folder=repo/'archive_20261007'
paths=sorted(p for p in folder.rglob('*') if p.is_file())
request=''.join('HEAD:'+p.relative_to(repo).as_posix()+'\n' for p in paths).encode('utf-8')
result=subprocess.run(['git','-C',str(repo),'cat-file','--batch'],input=request,capture_output=True);assert result.returncode==0,result.stderr
data=result.stdout;pos=0;source_objects=0
for p in paths:
    end=data.index(b'\n',pos);header=data[pos:end].decode();assert ' blob ' in header,header;size=int(header.rsplit(' ',1)[1]);pos=end+1;blob=data[pos:pos+size];pos+=size+1
    actual=hashlib.sha256(blob).hexdigest();expected=hashlib.sha256(p.read_bytes()).hexdigest();assert actual==expected,p
    if 'history_source_objects' in p.parts:assert actual==p.parent.name;source_objects+=1
assert pos==len(data)
head=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
remote=subprocess.run(['git','-C',str(repo),'ls-remote','origin','refs/heads/codex/archive-round2-20261007'],capture_output=True,text=True,check=True).stdout.split()[0];assert head==remote
summary=json.loads((BASE/'SOURCE_PUBLICATION_SUMMARY.json').read_text(encoding='utf-8'))
proof={**summary,'passed':True,'git_blobs_bytewise_verified':len(paths),'source_objects_sha256_verified':source_objects,'commit':head,'remote_commit':remote,'branch':'codex/archive-round2-20261007','url':'https://github.com/3371879035-lang/AI-gt/tree/codex/archive-round2-20261007/archive_20261007'}
(BASE/'SOURCE_PUSH_VERIFIED.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(proof,ensure_ascii=False,indent=2))
