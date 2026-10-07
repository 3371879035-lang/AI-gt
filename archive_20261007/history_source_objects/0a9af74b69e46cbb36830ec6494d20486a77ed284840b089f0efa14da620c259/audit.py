import pathlib,json,hashlib,urllib.request,ast
P=pathlib.Path(__file__).resolve().parent;ROOT=P.parents[1]
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=[ROOT/'reviews/PRIVILEGED_DISTILLATION_ROOT_ENGINEERING_RESULT_REVIEW.json',P.parent/'after_forest_cascade_feedback/main.py']
paths+=list((P.parent/'after_forest_cascade_feedback/actual_engineering/PRIVATE').rglob('*.json'))
old=pathlib.Path('D:/AI+钢铁2/research/20261003_until11')
paths+=list((old/'jobs').glob('GMDH*.json'))+list((old/'results').glob('GMDH*.json'))
seen=set();records=[];private=P/'PRIVATE_HISTORY';private.mkdir(exist_ok=True)
while paths:
    p=paths.pop(0)
    if p in seen or not p.exists():continue
    seen.add(p);s=p.read_text('utf-8-sig');obj=json.loads(s) if p.suffix=='.json' else s
    if p.suffix=='.py':ast.parse(s)
    records.append(dict(path=str(p),sha256=h(p),bytes_read=len(p.read_bytes()),content=obj))
    if isinstance(obj,dict):
        q=obj.get('source_directory')
        if q:paths+=list(pathlib.Path(q).glob('*.py'))
        q=obj.get('curves_path')
        if q:paths.append(pathlib.Path(q))
(private/'AUDIT_RECORDS.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf-8')
(P/'HISTORY_BINDINGS.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='content'} for r in records],ensure_ascii=False,indent=2),'utf-8')
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'source-only-research'}),timeout=30) as r:return r.read()
base='https://api.github.com/repos/heal-research/operon';commit=json.loads(get(base+'/commits/main'))['sha'];tree=json.loads(get(base+'/git/trees/'+commit+'?recursive=1'))['tree']
selected=[v['path'] for v in tree if v['type']=='blob' and ('mutation' in v['path'].lower() or 'crossover' in v['path'].lower() or 'selection' in v['path'].lower()) and v['path'].endswith(('.cpp','.hpp'))]
sources=[]
for name in selected[:8]:
    raw=get('https://raw.githubusercontent.com/heal-research/operon/'+commit+'/'+name);sources.append(dict(path=name,sha256=hashlib.sha256(raw).hexdigest(),source=raw.decode()))
(private/'AUTHOR_SOURCE.json').write_text(json.dumps(dict(repo='https://github.com/heal-research/operon',commit=commit,sources=sources),indent=2),'utf-8')
(P/'PRIMARY_SOURCE_RECEIPT.json').write_text(json.dumps(dict(repo='https://github.com/heal-research/operon',commit=commit,sources=[{k:v for k,v in s.items() if k!='source'} for s in sources],scope='architecture only, not authorimplementation; no externalweights/data/deps'),indent=2),'utf-8')
print(json.dumps(dict(records=len(records),commit=commit,authorfiles=[v['path'] for v in sources])))
