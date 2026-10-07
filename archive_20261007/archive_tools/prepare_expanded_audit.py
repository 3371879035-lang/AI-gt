import datetime, hashlib, json, os, shutil, re
from pathlib import Path
import fitz
from PIL import Image, ImageDraw
TEAM='AIC-2026-53177580-求放过-复赛-张一涵'
SOURCE=Path('D:/AI+钢铁5')/(TEAM+'-作品材料')/TEAM
ROOT=Path('D:/AI+钢铁5')/('展开目录独立复核_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
ROOT.mkdir()
for name in ['evidence','data','test_only_data','guard','pdf_pages']:(ROOT/name).mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
excluded_zip={ 'AIC-2026-53177580-训练好的模型参数文件.zip','AIC-2026-53177580-可复现训练脚本及推理代码.zip'}
files=[p for p in SOURCE.rglob('*') if p.is_file() and p.name not in excluded_zip]
manifest={p.relative_to(SOURCE).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
for phase in ['full','parameters']:
    dest=ROOT/('unpacked_'+phase)/TEAM
    for p in files:
        rel=p.relative_to(SOURCE)
        if phase=='parameters' and ('cache' in rel.parts or p.suffix.lower() in ['.csv','.npy','.npz','.zip'] or p.name=='e235_iron.txt'):continue
        if phase=='full' and (('time' in rel.parts and 'weights' in rel.parts and p.suffix=='.pt') or rel.as_posix() in ['AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib','AIC-2026-53177580-算法代码/e235_warm_expert/e235_model.joblib']):continue
        q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
        assert sha(q)==manifest[rel.as_posix()]['sha256']
    assert not any(p.name in excluded_zip for p in dest.rglob('*'))
data_source=Path('D:/AI+钢铁/决赛/官方数据')
data_hashes={}
for p in data_source.glob('*.csv'):
    shutil.copy2(p,ROOT/'data'/p.name);data_hashes[p.name]=sha(p)
    if p.name.startswith('test_'):shutil.copy2(p,ROOT/'test_only_data'/p.name)
old_guard=Path('D:/AI+钢铁5/解压诊断_20261007_211345/cold_direct/guard/sitecustomize.py').read_text(encoding='utf-8')
old_guard=old_guard.replace('sys.setprofile(_no_training_profile)',"if os.environ.get('AUDIT_PHASE')=='weights': sys.setprofile(_no_training_profile)")
(ROOT/'guard/sitecustomize.py').write_text(old_guard,encoding='utf-8')
report_pdf=SOURCE/'AIC-2026-53177580-技术方案.pdf'
docs={}
for label,p in [('technical',report_pdf),('official',Path('C:/Users/huani/Downloads/产业命题赛（AI＋钢铁）复赛作品提交要求.pdf'))]:
    doc=fitz.open(p);text='\n'.join(page.get_text() for page in doc)
    (ROOT/'evidence'/(label+'_pdf_text.txt')).write_text(text,encoding='utf-8')
    docs[label]={'pages':len(doc),'sha256':sha(p),'chinese_characters':len(re.findall(r'[\u4e00-\u9fff]',text)),'non_whitespace_characters':len(re.sub(r'\s+','',text))}
    if label=='technical':
        pages=[]
        for i,page in enumerate(doc):
            out=ROOT/'pdf_pages'/f'page_{i+1:02d}.png';page.get_pixmap(matrix=fitz.Matrix(1.3,1.3),alpha=False).save(out);pages.append(out)
        thumbw=320;thumbh=475;cols=3;rows=(len(pages)+cols-1)//cols
        contact=Image.new('RGB',(cols*thumbw,rows*thumbh),'#dddddd');draw=ImageDraw.Draw(contact)
        for i,p in enumerate(pages):
            im=Image.open(p);im.thumbnail((thumbw-10,thumbh-25));x=(i%cols)*thumbw;y=(i//cols)*thumbh
            contact.paste(im,(x+5,y+20));draw.text((x+8,y+3),f'Page {i+1}',fill='black')
        contact.save(ROOT/'pdf_pages/contact.png')
receipt={'root':str(ROOT),'source':str(SOURCE),'class_zip_files_excluded':sorted(excluded_zip),'source_files_without_class_zips':len(files),'model_parameter_files':sum(p.suffix in ('.pt','.joblib') for p in files),'time_experts':sum('/time/weights/' in p.as_posix() and p.suffix=='.pt' for p in files),'file_manifest':manifest,'official_data_sha256':data_hashes,'pdf_documents':docs,'python_runtime':'D:/python/python.exe','dependencies_reused_from_matching_installed_runtime':True,'originals_modified':False}
(ROOT/'evidence/SETUP.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
Path('D:/钢铁归档_20261007/CURRENT_SUBMISSION_AUDIT.txt').write_text(str(ROOT),encoding='utf-8')
print(json.dumps({k:v for k,v in receipt.items() if k!='file_manifest'},ensure_ascii=False,indent=2))
