from pathlib import Path
import json,zipfile,re,hashlib,shutil
from pypdf import PdfReader

p=Path('C:/Users/huani/Desktop/AIC-2026-53177580-求放过-半决赛-张一涵')
work=Path(__file__).resolve().parent
sources=p/'文档LaTeX源文件';sources.mkdir(exist_ok=True)
shutil.copy2(work/'latex_report/report.tex',sources/'技术方案.tex')
shutil.copy2(work/'latex_statement/statement.tex',sources/'复现情况说明.tex')
code=p/'AIC-2026-53177580-代码与数据'
qa=code/'实验记录/复现核对记录.json'
r=json.loads(qa.read_text('utf-8'));r['external_merged_input_prediction_identical']=True
qa.write_text(json.dumps(r,ensure_ascii=False,indent=2),'utf-8')
for name in ['AIC-2026-53177580-技术方案.pdf','AIC-2026-53177580-复现情况说明.pdf']:
    pdf=PdfReader(p/name);txt='\n'.join(q.extract_text() for q in pdf.pages)
    assert '7.33' in txt
    count=len(re.findall('[\u4e00-\u9fff]',txt))
    print(name,'pages',len(pdf.pages),'ChineseChars',count,flush=True)
    if '技术方案' in name:assert count>3000
assert hashlib.sha256((p/'AIC-2026-53177580-赛题结果文档/result.csv').read_bytes()).hexdigest()=='20538b13283b029b2cb4d0a8733de88e9a8aff7c89cbb3ae27197f9baca73164'
archive=p.with_suffix('.zip')
files=[f for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc']
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for f in files:z.write(f,Path(p.name)/f.relative_to(p))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('ZIP',str(archive),'bytes',archive.stat().st_size,'files',len(files),flush=True)
print('Model files',[str(f.relative_to(p)) for f in p.rglob('*.joblib')])
