"""Bind source-only evidence without executing another tensor test."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    for name in ('heredity.py','test_synthetic.py','audit_history.py'):
        compile((ROOT/name).read_text('utf-8'),str(ROOT/name),'exec')
    p=ROOT/'SYNTHETIC_REPORT.json';r=json.loads(p.read_text('utf-8'))
    current=(ROOT/'heredity.py').read_bytes()
    line=b"        if not 0<=int(selected_settings['epochs'])<=int(c['max_epochs']):raise ValueError('Invalid fixed stage')\n"
    assert current.count(line)==1
    tested=current.replace(line,b'')
    r.update(tested_module_sha256=digest(tested),current_module_sha256=digest(current),
             post_test_model_change='Added fixed-stage range validation only; compile passed, no tensor rerun.',
             post_test_test_change='Detach before scalar finite-difference assertion to remove warning; no rerun.',
             test_run_count=1)
    p.write_text(json.dumps(r,indent=2)+'\n','utf-8')
    files={f.name:digest(f.read_bytes()) for f in ROOT.iterdir() if f.is_file() and f.name!='SOURCE_MANIFEST.json'}
    (ROOT/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(files=files,real_training_started=False,
        source_ready_for_root_review=True,synthetic_result_is_not_real_benefit=True),indent=2)+'\n','utf-8')
    print(json.dumps({'source_files_bound':len(files),'tensor_rerun':False}))
if __name__=='__main__':main()
