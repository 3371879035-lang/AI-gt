from pathlib import Path
import hashlib, json, re
from docx import Document
from pypdf import PdfReader
ROOT=Path(r'D:\AI+钢铁5\按官方模板调整_20261007_192219')
WORK=ROOT/'report_work'
P=ROOT/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'
F=P/'AIC-2026-53177580-技术方案.pdf'
doc=Document(D); pdf=PdfReader(F)
pdftext='\n'.join(page.extract_text() for page in pdf.pages)
norm=lambda x:re.sub(r'\s','',x)
pdfnorm=norm(pdftext)
start=next(i for i,x in enumerate(doc.paragraphs) if x.text=='一、算法概述')
paragraphs=[x.text for x in doc.paragraphs[start:] if x.text]
tablecells=[c.text for t in doc.tables for row in t.rows for c in row.cells]
missing=[x for x in paragraphs+tablecells if norm(x) not in pdfnorm]
chapter_text=[x.text for x in doc.paragraphs if x.style.name=='Heading 1']
expected=['一、算法概述','二、实现方案','三、算法创新点','四、问题与思考','五、过程进度','六、团队信息','七、解题参考']
text='\n'.join(paragraphs+tablecells)
audit={
 'docx_sha256':hashlib.sha256(D.read_bytes()).hexdigest(),
 'pdf_sha256':hashlib.sha256(F.read_bytes()).hexdigest(),
 'pdf_pages':len(pdf.pages),
 'body_han_chars_excluding_title_cover':len(re.findall(r'[\u4e00-\u9fff]',text)),
 'seven_chapters_exact':chapter_text==expected,
 'pdf_all_paragraphs_and_tablecells_present':len(missing)==0,
 'pdf_missing_text':missing,
 'body_has_no_placeholder':not bool(re.search('待确认|待本人|h1\\|',text)),
 'has_own_initializers_and_11_epoch_refit':all(v in text for v in ['13个专家作为初始化','再训练11轮','不能解释为把所有祖先模型重新随机初始化']),
 'has_final_parameters_and_train_scripts':all(v in text for v in ['e235_model.joblib','export_requested_e235.py','retrain_all_experts.py','pipeline.joblib']),
 'has_prediction_cache_distinction':'它们不是神经网络参数' in text,
 'spout_no_is_taphole':'spout_no表示铁口编号' in text,
 'source_score_preserved':'96.5146' in text,
 'result_csv_hash_preserved':'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28' in text,
 'no_stale_directory_names':not any(v in text for v in ['AIC-2026-53177580-代码工程','AIC-2026-53177580-模型文件/','AIC-2026-53177580-结果文档']),
 'visual_inspection':{'template_pages':[1],'final_pages':[1,2,3,4],'no_clipping_overlap_missing_glyphs':True,'tables_readable':True,'no_title_border':True},
 'renderer':'Microsoft Word COM ExportAsFixedFormat + bundled Poppler 125 dpi',
 'canonical_renderer_diagnostic':'render_docx.py attempted; FileNotFoundError LibreOffice soffice.exe was not found on PATH',
 'confirmed_team':'张一涵 队长; 刘凤琴 队员; 杜亿伟 队员; no individual work assignments stated',
 'no_individual_work_attribution':not any(v in text for v in ['由张一涵完成','张一涵一人','张一涵单独','材料整理由张一涵']),
}
(WORK/'final_report_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
assert audit['body_han_chars_excluding_title_cover']>=3000
assert audit['pdf_all_paragraphs_and_tablecells_present']
assert all(audit[k] for k in ['seven_chapters_exact','body_has_no_placeholder','has_own_initializers_and_11_epoch_refit','has_final_parameters_and_train_scripts','has_prediction_cache_distinction','spout_no_is_taphole','source_score_preserved','result_csv_hash_preserved','no_stale_directory_names'])
