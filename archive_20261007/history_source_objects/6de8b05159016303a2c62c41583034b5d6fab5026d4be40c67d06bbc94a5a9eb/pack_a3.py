import json, subprocess, sys, zipfile, hashlib, re
from pathlib import Path
Z = Path('Z:/'); A3 = Z/'research'/'overnight_a3'
rep = A3/'OVERNIGHT_REPORT.md'
h = A3/'history.jsonl'
c = [json.loads(l)['msg'] for l in h.read_text(encoding='utf-8').splitlines() if 'CAND' in l] if h.exists() else []
print('A3 rounds=%d  report=%s' % (len(c), rep.exists()))
if c: print('   last:', c[-1][:110])
kits = list(A3.glob('*_kit'))
print('   kits:', [k.name for k in kits])
if rep.exists() and kits:
    kit = kits[0]
    out = Z/'T5_A3_final_322_submission.zip'
    tmp = kit/'final.csv'
    r = subprocess.run([sys.executable, str(kit/'code'/'assemble.py'), str(tmp)], capture_output=True, text=True)
    if r.returncode != 0:
        print('assemble failed:', r.stderr[-160:])
    else:
        if out.exists(): out.unlink()
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z: z.write(tmp, arcname='result.csv')
        chk = kit/'verify.csv'
        subprocess.run([sys.executable, str(kit/'code'/'assemble.py'), str(chk)], check=True, capture_output=True)
        m = json.loads((kit/'model'/'members.json').read_text(encoding='utf-8'))
        print('PACKED %s members=%d zip=%d B sha256=%s kit-BYTE-EXACT=%s' % (
            out.name, len(m), out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest()[:16],
            chk.read_bytes() == zipfile.ZipFile(out).read('result.csv')))
