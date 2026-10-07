import json, hashlib, zipfile, shutil, subprocess, sys
from pathlib import Path
PKG = Path(r'X:\T2_code_submission')
DST = Path(r'X:\AI_release'); DST.mkdir(exist_ok=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = sorted(p for p in PKG.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != 'result_check.csv')
man = {str(p.relative_to(PKG)).replace('\\','/'): dict(sha256=sha(p), size=p.stat().st_size) for p in files}
(PKG/'MANIFEST.json').write_text(json.dumps(dict(
    candidate='T2_6seed_ProductTime_322',
    official=dict(split='synthetic_round2_v2', samples=322, wmape_iron=0.035057, wmape_time=0.034711, score=96.5116,
                  source='official evaluator feedback, user reported'),
    submitted_result_sha256=sha(PKG/'evidence'/'submitted_result.csv'),
    formula='time = 0.5*MDV2_time + 0.5*mean(6 expert time); iron = champion iron (unchanged)',
    no_training_required=True, files=man), ensure_ascii=False, indent=1), encoding='utf-8')
(PKG/'SHA256SUMS.txt').write_text('\n'.join('%s  %s' % (sha(p), p.relative_to(PKG).as_posix()) for p in files) + '\n', encoding='utf-8')
z = DST/'T2_code_submission_20260928.zip'
if z.exists(): z.unlink()
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zz:
    for p in sorted(PKG.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:
            zz.write(p, 'T2_code_submission/' + p.relative_to(PKG).as_posix())
rz = DST/'qiufangguo_bf_tap_predict_round2.zip'
if rz.exists(): rz.unlink()
with zipfile.ZipFile(rz, 'w', zipfile.ZIP_DEFLATED) as zz:
    zz.write(PKG/'evidence'/'submitted_result.csv', 'result.csv')
print('files in package:', len(files))
print('code zip :', z, z.stat().st_size, 'entries', len(zipfile.ZipFile(z).namelist()))
print('result zip:', rz, rz.stat().st_size, 'entries', zipfile.ZipFile(rz).namelist())
# clean-room test from the code zip
sim = Path(r'C:\Users\huani\AppData\Local\Temp\t2_final_sim')
if sim.exists(): shutil.rmtree(sim)
with zipfile.ZipFile(z) as zz: zz.extractall(sim)
r = subprocess.run([sys.executable, str(sim/'T2_code_submission'/'run.py')], cwd=r'C:\Windows\Temp', capture_output=True, text=True)
out = sim/'T2_code_submission'/'result.csv'
ok = out.exists() and out.read_bytes() == (PKG/'evidence'/'submitted_result.csv').read_bytes()
print('clean-room stdout:', (r.stdout or '').strip()[:200])
print('clean-room BYTE-IDENTICAL:', ok, ' rows:', len(out.read_bytes().splitlines())-1 if out.exists() else -1)
