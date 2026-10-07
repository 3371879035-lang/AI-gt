import pathlib,json,hashlib,urllib.request,ast
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'source-only-research'}),timeout=30) as r:return r.read()
audit=[]
paths=[ROOT/'reviews/FOREST_CASCADE_ROOT_ENGINEERING_RESULT_REVIEW.json']
paths+=list((ROOT/'model_dream/after_local_rfm_feedback/actual_engineering/PRIVATE').rglob('*.json'))
old=pathlib.Path('D:/AI+钢铁2/research/20261002_until22')
for tag in ('E350_','E352_','E397_'):
    paths+=list((old/'jobs').glob(tag+'*.json'))+list((old/'results').glob(tag+'*.json'))
paths += [old/'multiplicative_rate_supervision.py',pathlib.Path('D:/AI+钢铁2/research/20261003_until11/line_history/next/warm_full_function.py')]
for p in paths:
    if not p.exists():continue
    text=p.read_text(encoding='utf-8-sig');entry={'path':str(p),'sha256':digest(p),'bytes_read':len(p.read_bytes())}
    if p.suffix=='.json':
        obj=json.loads(text);entry['content']=obj
        for key in ('curves_path','source_directory'):
            q=obj.get(key)
            if q and pathlib.Path(q).exists():
                qp=pathlib.Path(q)
                for f in ([qp] if qp.is_file() else list(qp.glob('*.py'))):
                    ft=f.read_text(encoding='utf-8-sig');audit.append({'path':str(f),'sha256':digest(f),'bytes_read':len(f.read_bytes()),'content':json.loads(ft) if f.suffix=='.json' else ft})
    else:ast.parse(text);entry['content']=text
    audit.append(entry)
(HERE/'HISTORY_BINDINGS.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
base='https://api.github.com/repos/lopezpaz/distillation_privileged_information'
tree=json.loads(get(base+'/git/trees/master?recursive=1'));commit=json.loads(get(base+'/commits/master'))['sha'];codes=[]
for item in tree['tree']:
    if item['path'].startswith('code/') and item['type']=='blob' and item['path'].endswith(('.py','.m','.R')):
        body=get('https://raw.githubusercontent.com/lopezpaz/distillation_privileged_information/'+commit+'/'+item['path']).decode('utf-8');codes.append({'path':item['path'],'sha256':hashlib.sha256(body.encode()).hexdigest(),'source_read':body})
(HERE/'PRIMARY_SOURCE_RECEIPT.json').write_text(json.dumps({'repo':base,'commit':commit,'code':codes,'scope':'architecture only; code not imported; no external data or weights'},indent=2),encoding='utf-8')
print(json.dumps({'historical_records':len(audit),'author_commit':commit,'author_code_files':len(codes)}))
