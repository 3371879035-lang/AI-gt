from pathlib import Path
import sys,shutil,json,ast,hashlib

WORK=Path(__file__).resolve().parent
PRE=Path('D:/AI钢铁/交付/C17_15分钟救援_20261102_1928')
PACK=Path('C:/Users/huani/Desktop/AIC-2026-53177580-求放过-半决赛-张一涵')
TEAM='AIC-2026-53177580'
CODE=PACK/(TEAM+'-代码与数据')
MODEL=PACK/(TEAM+'-模型文件')
RESULT=PACK/(TEAM+'-赛题结果文档')
for p in (CODE/'src',CODE/'data',CODE/'实验记录',MODEL,RESULT):p.mkdir(parents=True,exist_ok=True)

sys.path.insert(0,str(PRE/'code'))
base=PRE/'code/base16/round16_research_checkpoint'
opened=set()
def track(event,args):
    if event=='open' and isinstance(args[0],str):
        p=Path(args[0]).resolve()
        if p.is_relative_to(base) and p.is_file():opened.add(p)
sys.addaudithook(track)
import runtime
import joblib
model=joblib.load(PRE/'trained_minimum_mean/model.joblib')
model.predict(runtime.XT)
modules=[]
for name,module in list(sys.modules.items()):
    f=getattr(module,'__file__',None)
    if f and Path(f).is_relative_to(base):
        f=Path(f)
        if f.suffix=='.py':opened.add(f);modules.append(name)

legacy=CODE/'src/legacy/round16_research_checkpoint'
copied=[]
for f in sorted(opened):
    if f.suffix=='.pyc':continue
    target=legacy/f.relative_to(base)
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,target)
    copied.append(str(target.relative_to(CODE)))
for f in base.rglob('frozen*.json'):
    target=legacy/f.relative_to(base);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,target)
(legacy/'outputs').mkdir(exist_ok=True)
shutil.copy2(base/'outputs/model16.joblib',legacy/'outputs/model16.joblib')

# Keep the exact numerical class implementations and remove exploratory entry points.
selection={
    'rebuilt_modules.py':{'TIME','CORE','fields','GroupedLattice','CubicPursuit','RebuiltC17'},
    'restored_curvature.py':{'RestoredCurvature'},
    'rescue_iron_mixed.py':{'evaluate','derivatives','matrices','MixedKernelCurvature'},
    'trace_cubic.py':{'TraceCubicPursuit'},
    'whitened_cubic.py':{'WhitenedCubicPursuit'},
    'check_identified_formula.py':{'FormulaCubic'},
}
imports={
    'rebuilt_modules.py':'from copy import deepcopy\nfrom itertools import product\nimport numpy as np\nfrom scipy.special import erf,logsumexp\nfrom scipy.optimize import minimize\nfrom sklearn.preprocessing import StandardScaler\n',
    'restored_curvature.py':'from copy import deepcopy\nimport numpy as np\nfrom sklearn.preprocessing import StandardScaler\nfrom rebuilt_modules import CORE\n',
    'rescue_iron_mixed.py':'import math\nimport numpy as np\nimport mpmath as mp\nfrom restored_curvature import RestoredCurvature\nfrom rebuilt_modules import CORE\n',
    'trace_cubic.py':'from rebuilt_modules import CubicPursuit\n',
    'whitened_cubic.py':'from trace_cubic import TraceCubicPursuit\n',
    'check_identified_formula.py':'from copy import deepcopy\nimport numpy as np\nfrom sklearn.preprocessing import StandardScaler\nfrom scipy.optimize import minimize\nfrom whitened_cubic import WhitenedCubicPursuit\n',
}
for filename,names in selection.items():
    source=(PRE/'code'/filename).read_text('utf-8');tree=ast.parse(source);lines=source.splitlines(keepends=True)
    chunks=[]
    for node in tree.body:
        name=getattr(node,'name',None)
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):name=node.targets[0].id
        if name not in names:continue
        if isinstance(node,ast.ClassDef):
            if name in ('TraceCubicPursuit','WhitenedCubicPursuit'):
                methods=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__']
                chunks.append(lines[node.lineno-1]+''.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in methods))
                continue
            if name=='RebuiltC17':
                methods=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ('components','predict')]
                chunks.append(lines[node.lineno-1]+''.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in methods));continue
            if name=='CubicPursuit':
                methods=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ('__init__','raw','coordinates','design','predict')]
                chunks.append(lines[node.lineno-1]+''.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in methods));continue
        chunks.append(''.join(lines[node.lineno-1:node.end_lineno]))
    (CODE/'src'/filename).write_text('"""Frozen reconstruction implementation; numerical operations retained from the verified candidate."""\n'+imports[filename]+'\n\n'+'\n\n'.join(chunks)+'\n','utf-8')

(CODE/'src/runtime.py').write_text('''from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'legacy/round16_research_checkpoint'
sys.path.insert(0,str(BASE))
from setup16 import X,Y,XT,CTX,D,TEST
import joblib
def load_base():return joblib.load(BASE/'outputs/model16.joblib')
''','utf-8')
shutil.copy2(PRE/'trained_minimum_mean/model.joblib',MODEL/'model.joblib')
shutil.copy2(PRE/'recipe_minimum_mean.json',CODE/'config.json')
shutil.copy2(PRE/'requirements.txt',CODE/'requirements.txt')
runtime.D.to_csv(CODE/'data/train_merged.csv',index=False,float_format='%.17g',lineterminator='\n')
runtime.TEST.to_csv(CODE/'data/test_merged.csv',index=False,float_format='%.17g',lineterminator='\n')
shutil.copy2('D:/AI钢铁/round17_retrained_log_constraints/reference_c17.csv',RESULT/'result.csv')
shutil.copy2('C:/Users/huani/Downloads/round17_validation_metrics.json',CODE/'实验记录/round17_validation_metrics.json')
(WORK/'package_inventory.json').write_text(json.dumps(dict(root=str(PACK),code=str(CODE),model=str(MODEL),result=str(RESULT),legacy_files=copied,loaded_legacy_modules=modules),ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(dict(root=str(PACK),legacy_file_count=len(copied),legacy_bytes=sum(p.stat().st_size for p in legacy.rglob('*') if p.is_file()),reference_sha256=hashlib.sha256((RESULT/'result.csv').read_bytes()).hexdigest()),ensure_ascii=False,indent=2))
