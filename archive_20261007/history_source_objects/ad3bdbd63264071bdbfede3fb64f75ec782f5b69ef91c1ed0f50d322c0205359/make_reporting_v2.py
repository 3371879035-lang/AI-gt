"""Mechanical JSON-only reporting repair; original helper/source remain immutable."""
import ast,hashlib,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent
old=HERE/'run.py';text=old.read_text('utf-8')
assert hashlib.sha256(old.read_bytes()).hexdigest()=='922bdf77ba9341fb77a8550bbc3038b412e031b99c1f34bbae6965f854c3d825'
line="def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\\n','utf-8')"
replacement='''def json_safe(value):
    if isinstance(value,dict):return {key:json_safe(v) for key,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if type(value).__module__.split('.')[0]=='numpy' and hasattr(value,'tolist'):return json_safe(value.tolist())
    raise TypeError('Unsupported report value '+type(value).__name__)
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(json_safe(v),indent=2,allow_nan=False)+'\\n','utf-8')'''
assert text.count(line)==1
new=text.replace(line,replacement).replace("sha(HERE/'run.py')","sha(pathlib.Path(__file__).resolve())").replace("str(HERE/'run.py')","str(pathlib.Path(__file__).resolve())")
ast.parse(new);(HERE/'run_v2.py').write_text(new,'utf-8')
print(hashlib.sha256((HERE/'run_v2.py').read_bytes()).hexdigest())
