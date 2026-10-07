import json, hashlib, shutil, subprocess, sys, zipfile
from pathlib import Path
REL = Path(r'X:\AI_release')
ROOT = [p for p in REL.iterdir() if p.is_dir() and p.name.endswith('\u961f\u957f\u59d3\u540d')][0]
CD = ROOT/(ROOT.name.split('-')[0] + '-\u4ee3\u7801\u4e0e\u6570\u636e') if False else None
CD = [p for p in ROOT.iterdir() if p.is_dir() and p.name.endswith('\u4ee3\u7801\u4e0e\u6570\u636e')][0]
MD = [p for p in ROOT.iterdir() if p.is_dir() and p.name.endswith('\u6a21\u578b\u6587\u4ef6')][0]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# 1) drop stale in-folder manifests
for f in ('MANIFEST.json', 'SHA256SUMS.txt'):
    q = CD/f
    if q.exists(): q.unlink(); print('removed stale', f)
# 2) rewrite README with the official layout
readme = CD/'README.md'
readme.write_text('''# \u6c42\u653e\u8fc7 \u2014\u2014 \u590d\u8d5b\u4f5c\u54c1\u8bf4\u660e\uff08\u4ee3\u7801\u4e0e\u6570\u636e\uff09

**\u7ebf\u4e0a\u6210\u7ee9**\uff1a`split=synthetic_round2_v2, samples=322, wmape_iron=0.035057, wmape_time=0.034711, \u603b\u5f97\u5206 96.5116`

## 1. \u4e00\u952e\u590d\u73b0\uff08\u79bb\u7ebf\u3001\u65e0\u9700\u8bad\u7ec3\u3001< 1 \u79d2\uff09
```bash
pip install numpy            # \u7ec4\u88c5\u8def\u5f84\u4ec5\u9700 numpy\uff1b\u8bad\u7ec3\u8def\u5f84\u89c1 requirements.txt
python run.py                # \u5728\u5f53\u524d\u76ee\u5f55\u751f\u6210 result.csv
python code/assemble.py D:/out.csv   # \u4e5f\u53ef\u6307\u5b9a\u8f93\u51fa\u8def\u5f84
```
\u811a\u672c\u4f1a\u6253\u5370\u8f93\u51fa\u6587\u4ef6\u7684 sha256\uff0c\u5e94\u7b49\u4e8e\u63d0\u4ea4\u4ef6\u7684
`1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a`\u3002

## 2. \u4f5c\u54c1\u76ee\u5f55\u7ed3\u6784\uff08\u6309\u5b98\u65b9\u9644\u4ef62\u89c4\u5b9a\uff09
```
\u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u6c42\u653e\u8fc7-\u590d\u8d5b-\u961f\u957f\u59d3\u540d/
  \u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u6280\u672f\u65b9\u6848.PDF        \u6280\u672f\u62a5\u544a\uff08PDF\uff0c\u7ea6 3700 \u5b57\uff09
  \u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u6a21\u578b\u6587\u4ef6/            \u6a21\u578b\u4ea7\u7269\uff08\u4e13\u5bb6\u8f93\u51fa\u3001\u65f6\u957f\u57fa\u7ebf\u3001\u94c1\u6c34\u5217\u6765\u6e90\uff09
  \u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u4ee3\u7801\u4e0e\u6570\u636e/        \u672c\u76ee\u5f55
    run.py                   \u4e00\u952e\u590d\u73b0\u5165\u53e3
    code/assemble.py         \u6a21\u578b\u52a0\u8f7d + \u9884\u6d4b\u63a8\u7406 + \u5199\u51fa result.csv\uff08\u6743\u5a01\u8def\u5f84\uff09
    code/data_io.py          \u5b98\u65b9\u6570\u636e\u8bfb\u53d6\u4e0e\u7279\u5f81\u540d\u5b9a\u4e49
    code/distribution.py     \u51bb\u7ed3\u7684\u4e13\u5bb6\u6a21\u578b\u7ed3\u6784
    code/recipe.json         \u51bb\u7ed3\u8d85\u53c2
    code/train_experts.py    \u53ef\u9009\u8bad\u7ec3\u811a\u672c\uff08\u968f\u673a\u8fc7\u7a0b\uff0c\u89c1 \u00a74\uff09
    docs/                    \u6280\u672f\u62a5\u544a\u6e90\u6587\u4ef6\u3001\u65b9\u6cd5\u3001\u53ef\u590d\u73b0\u6027\u8bf4\u660e\u3001\u5bf9\u7167\u8868
    evidence/                \u63d0\u4ea4\u539f\u4ef6\u4e0e\u5b98\u65b9\u56de\u6267\u3001\u94c1\u6c34\u94fe\u4e0a\u6e38\u63d0\u4ea4\u4ef6
    requirements.txt         \u4f9d\u8d56
    environment.yml          \u7b49\u4ef7 conda \u73af\u5883
    README-\u6570\u636e\u8bf4\u660e.md      \u6570\u636e\u4f7f\u7528\u8bf4\u660e
```
**\u8f93\u5165**\uff1a\u540c\u7ea7\u300c\u6a21\u578b\u6587\u4ef6\u300d\u76ee\u5f55\u4e0b\u7684\u51bb\u7ed3\u4ea7\u7269\uff1b\u8bad\u7ec3\u8def\u5f84\u53e6\u9700\u5b98\u65b9\u6570\u636e\u96c6\u3002
**\u8f93\u51fa**\uff1a\u8fd0\u884c\u76ee\u5f55\u4e0b\u7684 `result.csv`\uff08`sample_id,pred_tap_iron,pred_tap_time_len`\uff0c322 \u884c\uff09\u3002

## 3. \u65b9\u6cd5
- \u94c1\u6c34\u5217\uff1a\u672c\u961f\u51a0\u519b\u63d0\u4ea4\uff08ProductAugmented_322\uff0c\u5b98\u65b9 96.5067\uff09\u7684\u94c1\u6c34\u5217\uff0c\u9010\u4f4d\u672a\u6539\uff1b
- \u65f6\u957f\u5217\uff1a`0.5 \u00d7 MDV2_time + 0.5 \u00d7 mean(6 \u4e2a\u4e13\u5bb6\u7684\u65f6\u957f\u9884\u6d4b)`\uff1b
- \u4e13\u5bb6\u79cd\u5b50\uff1a260927 260928 260931 260932 260933 260934\uff0c\u7ed3\u6784 = `code/distribution.py`\uff0c\u8d85\u53c2 = `code/recipe.json`\u3002

## 4. \u53ef\u590d\u73b0\u6027\uff08\u91cd\u8981\uff09
- **\u6743\u5a01\u8def\u5f84**\uff1a`run.py` / `code/assemble.py` \u53ea\u505a\u52a0\u8f7d\u4e0e\u52a0\u6743\u5e73\u5747\uff0c**\u7eaf numpy\u3001\u9010\u4f4d\u53ef\u590d\u73b0**\uff0c\u4efb\u610f\u673a\u5668/\u73af\u5883\u8f93\u51fa\u540c\u4e00\u4e2a `result.csv`\u3002
- **\u8bad\u7ec3\u8def\u5f84**\uff1a`code/train_experts.py` \u63d0\u4f9b\u5b8c\u6574\u8bad\u7ec3\u4ee3\u7801\u4e0e\u968f\u673a\u79cd\u5b50\u3002\u795e\u7ecf\u7f51\u7edc\u8bad\u7ec3\u662f\u968f\u673a\u8fc7\u7a0b\uff1a\u6362\u673a\u5668\u91cd\u8bad\u5b9e\u6d4b\u65f6\u957f\u9884\u6d4b\u6f02\u79fb **mean 0.234 \u5206\u949f / max 1.505 \u5206\u949f**\uff1b\u540c\u673a\u91cd\u8dd1\u65e9\u505c\u8f6e\u6570\u4ea6\u4f1a\u53d8\u5316\u3002
  \u56e0\u6b64**\u7ed3\u679c\u590d\u73b0\u4ee5\u6743\u5a01\u8def\u5f84\u4e3a\u51c6**\uff0c\u8bad\u7ec3\u811a\u672c\u7528\u4e8e\u8bf4\u660e\u6a21\u578b\u7ed3\u6784\u4e0e\u8bad\u7ec3\u8fc7\u7a0b\u3002
- \u672c\u4f5c\u54c1\u4e0d\u4f9d\u8d56\u7f51\u7edc\u3001\u4e0d\u4f9d\u8d56 GPU\u3001\u4e0d\u4f7f\u7528\u6bd4\u8d5b\u6807\u7b7e\u3002

## 5. \u73af\u5883
Python 3.10+ / numpy 2.4.2\uff08\u7ec4\u88c5\u4ec5\u9700 numpy\uff09\uff1b\u8bad\u7ec3\u8def\u5f84\u53e6\u9700 pandas/scipy/torch\uff08\u89c1 requirements.txt \u4e0e environment.yml\uff09\u3002
''', encoding='utf-8')
print('README rewritten')
# 3) append official mapping to CHECKLIST
cl = CD/'docs'/'CHECKLIST.md'
cl.write_text(cl.read_text(encoding='utf-8') + '''
## \u6309\u5b98\u65b9\u9644\u4ef62\u300a\u590d\u8d5b\u4f5c\u54c1\u63d0\u4ea4\u8981\u6c42\u300b\u7684\u5bf9\u5e94
| \u9644\u4ef62 \u8981\u6c42 | \u672c\u4f5c\u54c1 |
|---|---|
| \u6839\u6587\u4ef6\u5939\u547d\u540d\uff1a\u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u56e2\u961f\u540d\u79f0-\u590d\u8d5b-\u961f\u957f\u59d3\u540d | \u5df2\u6309\u6b64\u547d\u540d\uff08\u7f16\u53f7\u4e0e\u961f\u957f\u59d3\u540d\u4ee5\u62a5\u540d\u7cfb\u7edf\u4e3a\u51c6\u586b\u5199\uff09 |
| \u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u6280\u672f\u65b9\u6848.PDF | \u540c\u540d PDF\uff08\u7ea6 3700 \u5b57\uff09 |
| \u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u6a21\u578b\u6587\u4ef6 | \u540c\u540d\u76ee\u5f55 |
| \u53c2\u8d5b\u56e2\u961f\u7f16\u53f7-\u4ee3\u7801\u4e0e\u6570\u636e/ | \u540c\u540d\u76ee\u5f55 |
| \u4f5c\u54c1\u4e0a\u4f20\u65b9\u5f0f\uff1a\u6574\u4f53\u4e0a\u4f20\u7f51\u76d8\u5e76\u5728\u62a5\u540d\u7cfb\u7edf\u586b\u5199\u5206\u4eab\u94fe\u63a5 | \u7531\u53c2\u8d5b\u961f\u5458\u5b8c\u6210\uff08\u5efa\u8bae\u767e\u5ea6\u7f51\u76d8\u3001\u6c38\u4e45\u6709\u6548\u3001\u81ea\u52a8\u586b\u5145\u63d0\u53d6\u7801\uff09 |
''', encoding='utf-8')
print('CHECKLIST updated')
# 4) regenerate fresh manifest at ROOT
files = sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name not in ('MANIFEST.json', 'SHA256SUMS.txt'))
man = {p.relative_to(ROOT).as_posix(): dict(sha256=sha(p), size=p.stat().st_size) for p in files}
(ROOT/'MANIFEST.json').write_text(json.dumps(dict(
    team='\u6c42\u653e\u8fc7', round='\u590d\u8d5b',
    official=dict(split='synthetic_round2_v2', samples=322, wmape_iron=0.035057, wmape_time=0.034711, score=96.5116),
    submitted_result_sha256=sha(CD/'evidence'/'submitted_result.csv'),
    formula='time = 0.5*MDV2_time + 0.5*mean(6 expert time); iron = champion iron (unchanged)',
    files=man), ensure_ascii=False, indent=1), encoding='utf-8')
(ROOT/'SHA256SUMS.txt').write_text('\n'.join('%s  %s' % (sha(p), p.relative_to(ROOT).as_posix()) for p in files) + '\n', encoding='utf-8')
print('fresh manifest entries:', len(man))
# 5) re-verify end-to-end
sim = Path(r'C:\Users\huani\AppData\Local\Temp\t2_qa_sim')
if sim.exists(): shutil.rmtree(sim)
shutil.copytree(ROOT, sim)
run = sim/(CD.name)/'run.py'
cwd = Path(r'C:\Windows\Temp'); (cwd/'result.csv').unlink(missing_ok=True)
r = subprocess.run([sys.executable, str(run)], cwd=str(cwd), capture_output=True, text=True)
out = cwd/'result.csv'
ref = (CD/'evidence'/'submitted_result.csv').read_bytes()
ok = out.exists() and out.read_bytes() == ref
print('run rc=%s  stdout=%s' % (r.returncode, (r.stdout or '').strip()[:90]))
print('FINAL BYTE-IDENTICAL:', ok, ' rows:', len(out.read_bytes().splitlines())-1 if out.exists() else -1)
if r.stderr: print('stderr:', r.stderr.strip()[-300:])
# 6) rezip
z = REL/'submission_folder.zip'
if z.exists(): z.unlink()
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zz:
    for p in sorted(ROOT.rglob('*')):
        if p.is_file(): zz.write(p, str(ROOT.name) + '/' + p.relative_to(ROOT).as_posix())
print('zip:', z, z.stat().st_size)
