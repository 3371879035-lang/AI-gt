from pathlib import Path
import json,re,hashlib,unicodedata
from docx import Document
from pypdf import PdfReader
R=Path(r'D:\AI+钢铁5\单包分类交付_20261007_203744'); W=R/'report_work'; P=R/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=W/'report_authoring.docx'; F=P/'AIC-2026-53177580-技术方案.pdf'; T=W/'AIC-2026-53177580-技术方案.tex'; M=P/'AIC-2026-53177580-README.md'
doc=Document(D); pdf=PdfReader(F)
content=json.loads((W/'report_content_audit.json').read_text(encoding='utf-8'))
norm=lambda s:re.sub(r'\s','',unicodedata.normalize('NFKC',s))
text=(W/'latex_pdf_mupdf_text.txt').read_text(encoding='utf-8')
text=re.sub(r'(?m)^2026 第八届全球校园人工智能算法精英大赛\s*$','',text)
text=re.sub(r'(?m)^[1-9]\s*$','',text)
pdfnorm=norm(text)
paras=[p.text for p in doc.paragraphs if p.text]
cells=[c.text for tb in doc.tables for row in tb.rows for c in row.cells]
missing=[s for s in paras+cells if norm(s) not in pdfnorm]
log=(W/'latex_build/AIC-2026-53177580-技术方案.log').read_text(encoding='utf-8',errors='replace')
tex=T.read_text(encoding='utf-8'); md=M.read_text(encoding='utf-8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks={
 'docx_matches_authoring_audit':sha(D)==content['docx_sha256'],
 'all_docx_paragraphs_and_table_cells_preserved_in_pdf':not missing,
 'standalone_source':not re.search(r'\\(?:input|include|includegraphics|bibliography)\b',tex),
 'no_overfull_boxes':'Overfull' not in log,
 'no_missing_glyphs':'Missing character' not in log,
 'xelatex_completed':bool(re.search(r'Output written on .*\(%d pages\)'%len(pdf.pages),log)),
 'latex_final_pdf':pdf.metadata.get('/Producer','').startswith('xdvipdfmx'),
 'body_ge_3000_han':content['body_han_chars_excluding_title_cover']>=3000,
 'overview_300_to_500_han':300<=content['overview_han_chars']<=500,
 'no_false_team_work_attribution':not any(s in pdfnorm for s in ['由张一涵完成','张一涵一人','张一涵单独','材料整理由张一涵']),
 'time_weights_and_training_scripts_described':'181个.pt文件和MODEL_MANIFEST.json' in pdfnorm and 'retrain_all_experts.py' in pdfnorm and 'predict_all_experts.py' in pdfnorm,
 'weights_mode_cache_boundary_described':'不读取随包冻结预测缓存' in pdfnorm,
 'fixed_recipe_distinguished_from_learned_parameters':'为固定配方' in pdfnorm,
 'e235_own_init_11_epoch_refit_preserved':'再训练11轮' in pdfnorm,
 'prediction_cache_not_parameter_distinction':'.npz与.npy仍是冻结预测缓存' in pdfnorm,
 'source_score_preserved':'96.5146' in pdfnorm,
 'csv_hash_preserved':'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28' in pdfnorm,
 'readme_component_pair_table':'最终组件 | 已训练参数与直接推理入口 | 可复现训练入口' in md,
 'readme_model_manifest_correct':'MODEL_MANIFEST.json' in md and 'manifest.json' not in md,
 'readme_total_parameter_count':'合计 229 个' in md,
 'one_outer_zip_with_two_inner_zips':'## 八、主包内的两个分类ZIP' in md and '包旁边另外提供' not in md,
 'extract_to_parent_explicit':'extractall(r.parent)' in md,
 'pdf_only_submission':'技术报告仅交付PDF' in md and not any(x.suffix.lower() in ['.docx','.tex'] for x in P.rglob('*')),
 'six_outer_files':len([x for x in P.rglob('*') if x.is_file()])==6,
 'inner_zip_hashes_preserved':all(sha(P/n)==h for n,h in content['inner_zip_sha256'].items()),
 'readme_weights_entry_prioritized':'实际模型复现优先运行第六节的 `weights` 入口' in md,
 'readme_test_only_weights_input_explicit':'`weights` 参数推理只需两张 test 特征表' in md,
 'canonical_iron_route_accurate':'v20y.joblib' in pdfnorm and '独立对象只作不超过1e-8的交叉核对' in pdfnorm,
 'executed_weights_proof_explicit':'14.37秒完成' in pdfnorm and '721.36秒完成' in pdfnorm,
}
audit={
 'passed':False,'tex_sha256':sha(T),'pdf_sha256':sha(F),'docx_sha256':sha(D),'readme_sha256':sha(M),
 'pdf_pages':len(pdf.pages),'authoring_docx_submitted':False,'tex_submitted':False,
 'body_han_chars_excluding_title_cover':content['body_han_chars_excluding_title_cover'],'overview_han_chars':content['overview_han_chars'],
 'checks':checks,'missing_docx_text':missing,
 'renderer':'XeLaTeX TeX Live 2026 + xdvipdfmx + bundled Poppler 125 dpi',
 'docx_role':'audit-only authoring reference; only PDF submitted',
 'text_verification_extractor':'MuPDF; pypdf font mapping incorrect for Fandol',
 'page_header_handling':'Only exact running header and standalone page-number lines removed, then NFKC and whitespace normalization',
 'compiler_executable':r'D:\texlive\2026\bin\windows\xelatex.exe',
 'compile_command':['D:/texlive/2026/bin/windows/xelatex.exe','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-output-directory=latex_build',T.as_posix()],
 'compile_passes':2,'source_no_external_project_files':checks['standalone_source'],
 'builtin_compiler_status':'compile-failed: Tectonic font resolver could not find TeX Gyre Termes; actual local XeLaTeX succeeded',
 'warnings':re.findall(r'^.*(?:Warning|Underfull|Overfull|Missing character).*$' ,log,re.M),
 'visual_inspection':{'pdf_pages':[],'passed':False},
 'training_and_weights_execution_proof':content['new_weights_execution_validation'],
 'confirmed_team':content['confirmed_team'],'no_individual_work_attribution':True,
}
(W/'latex_report_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
(W/'final_report_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'checks':checks,'missing':missing,'body_chars':audit['body_han_chars_excluding_title_cover'],'overview_chars':audit['overview_han_chars'],'pdf_pages':audit['pdf_pages'],'docx_submitted':False},ensure_ascii=False))
assert all(checks.values()),'Report verification failed'
