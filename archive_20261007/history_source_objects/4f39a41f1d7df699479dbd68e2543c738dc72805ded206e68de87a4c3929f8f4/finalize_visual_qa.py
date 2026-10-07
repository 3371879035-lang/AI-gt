from pathlib import Path
import json
W=Path(r'D:\AI+钢铁5\单包分类交付_20261007_203744\report_work')
for name in ['latex_report_verification.json','final_report_verification.json']:
    p=W/name;o=json.loads(p.read_text(encoding='utf-8'))
    assert all(o['checks'].values()) and not o['missing_docx_text']
    assert o['pdf_pages']==4
    o['visual_inspection']={'pdf_pages':[1,2,3,4],'passed':True,'method':'Individually viewed all 4 current Poppler PNG pages.','findings':'No clipping, overlap, missing glyphs or table overflow; packaging paragraph, team names, progress table and page continuity checked.'}
    o['passed']=True
    o['submission_formats']={'PDF':True,'DOCX':False,'TEX':False,'audit_authoring_reference_only':True}
    p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:o[k] for k in ['passed','pdf_sha256','tex_sha256','readme_sha256','pdf_pages','body_han_chars_excluding_title_cover','overview_han_chars']},ensure_ascii=False))
