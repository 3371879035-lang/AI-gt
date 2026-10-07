from pathlib import Path
import json
root = Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000\report_work')
inspection = {
    'pdf_pages': [1, 2, 3, 4],
    'docx_pages': [1, 2, 3, 4],
    'passed': True,
    'method': 'Viewed all 8 current page PNGs individually from bundled Poppler, checked paragraphs, table boundaries, auxiliary scope and team names.',
    'findings': 'Readable and complete; no clipping, overlap, missing glyphs or unintended fifth page. LaTeX Underfull hbox is visually benign.'
}
for name in ['latex_report_verification.json', 'final_report_verification.json']:
    path = root / name
    obj = json.loads(path.read_text(encoding='utf-8'))
    assert all(obj['checks'].values())
    assert not obj['missing_docx_text']
    assert obj['pdf_pages'] == 4 and obj['docx_visual_pdf_pages'] == 4
    obj['visual_inspection'] = inspection
    obj['passed'] = True
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('All 4 LaTeX pages and 4 Word pages visually accepted.')
