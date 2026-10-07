import pathlib,json,hashlib,urllib.request,ast
P=pathlib.Path(__file__).resolve().parent;ROOT=P.parents[1];private=P/'PRIVATE_HISTORY';private.mkdir(exist_ok=True)
paths=list((P.parent/'after_privileged_distillation_feedback/actual_engineering/PRIVATE').rglob('*.json'))
paths += [P.parent/'after_privileged_distillation_feedback/main.py',P.parent/'after_privileged_distillation_feedback/actual_engineering/run.py']
paths += list((ROOT/'reviews').glob('SYMBOLIC_TOPOLOGY*.json'))
old=pathlib.Path('D:/AI+钢铁2/research/20261003_until11')
paths+=list((old/'jobs').glob('GMDH*.json'))+list((old/'results').glob('GMDH*.json'))
seen=set();records=[]
while paths:
    f=paths.pop(0)
    if f in seen or not f.exists():continue
    seen.add(f);text=f.read_text('utf-8-sig');obj=json.loads(text) if f.suffix=='.json' else text
    if f.suffix=='.py':ast.parse(text)
    records.append(dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes_read=len(f.read_bytes()),content=obj))
    if isinstance(obj,dict):
        if obj.get('source_directory'):paths+=list(pathlib.Path(obj['source_directory']).glob('*.py'))
        if obj.get('curves_path'):paths.append(pathlib.Path(obj['curves_path']))
(private/'HISTORY.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf-8')
(P/'HISTORY_BINDINGS.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='content'} for x in records],ensure_ascii=False,indent=2),'utf-8')
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'source-only-research'}),timeout=30) as r:return r.read()
base='https://api.github.com/repos/KindXiaoming/pykan';commit=json.loads(get(base+'/commits/master'))['sha'];sources=[]
for name in ('kan/KANLayer.py','kan/spline.py','kan/MultKAN.py'):
    raw=get('https://raw.githubusercontent.com/KindXiaoming/pykan/'+commit+'/'+name);sources.append(dict(path=name,sha256=hashlib.sha256(raw).hexdigest(),source=raw.decode()))
(private/'AUTHOR_SOURCE.json').write_text(json.dumps(dict(commit=commit,sources=sources),indent=2),'utf-8')
(P/'PRIMARY_SOURCE_RECEIPT.json').write_text(json.dumps(dict(repo='https://github.com/KindXiaoming/pykan',commit=commit,sources=[{k:v for k,v in q.items() if k!='source'} for q in sources],scope='architecture-only independent implementation; no externaldata/weights/deps'),indent=2),'utf-8')
print(json.dumps(dict(history_records=len(records),author_commit=commit)))
