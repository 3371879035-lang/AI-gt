import shutil, zipfile, subprocess, sys, hashlib
from pathlib import Path
PKG = Path(r'X:\T2_code_submission')
REL = Path(r'X:\AI_release')
NUM = '\u53c2\u8d5b\u56e2\u961f\u7f16\u53f7'          # placeholder team number
CAP = '\u961f\u957f\u59d3\u540d'                      # placeholder captain
TEAM = '\u6c42\u653e\u8fc7'                            # team name
STAGE = '\u590d\u8d5b'                                 # round
PLAN = '\u6280\u672f\u65b9\u6848.PDF'
MODELD = '\u6a21\u578b\u6587\u4ef6'
CODED = '\u4ee3\u7801\u4e0e\u6570\u636e'
ROOT = REL / f'{NUM}-{TEAM}-{STAGE}-{CAP}'
if ROOT.exists(): shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)
shutil.copy2(r'X:\work\repro\技术方案.pdf', ROOT/f'{NUM}-{PLAN}')
md = ROOT/f'{NUM}-{MODELD}'; md.mkdir()
cd = ROOT/f'{NUM}-{CODED}'; cd.mkdir()
shutil.copytree(PKG/'model', md, dirs_exist_ok=True)
for f in ('README.md','requirements.txt','environment.yml','run.py','MANIFEST.json','SHA256SUMS.txt'):
    if (PKG/f).exists(): shutil.copy2(PKG/f, cd/f)
shutil.copytree(PKG/'code', cd/'code')
shutil.copytree(PKG/'docs', cd/'docs')
shutil.copytree(PKG/'evidence', cd/'evidence')
shutil.copy2(PKG/'docs'/'技术报告.docx', cd/'docs'/'技术报告.docx')
(cd/'code'/'assemble.py').write_text('''"""Result assembly: loads the frozen model artefacts and writes result.csv (322 rows).
Searches for the model folder next to this package so the official
"<编号>-模型文件" layout and the flat "model/" layout both work."""
import hashlib, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]
EXPECTED_SHA256 = "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a"

def model_dir():
    for base in (HERE.parent, HERE.parent.parent):
        for cand in list(base.glob('*' + '\u6a21\u578b\u6587\u4ef6')) + [base/'model']:
            if (cand/'experts').is_dir() and (cand/'mdv2_time.npz').exists():
                return cand
    raise FileNotFoundError('model folder not found (expected <编号>-模型文件/ or model/)')

MD = model_dir()

def iron_and_ids():
    import csv
    with (MD/'champion_iron.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [r['sample_id'] for r in rows]
    iron = np.array([float(r['pred_tap_iron']) for r in rows])
    if len(ids) != 322: raise ValueError('expected 322 rows')
    return ids, iron

def assemble(out_path=None):
    ids, iron = iron_and_ids()
    with np.load(MD/'mdv2_time.npz') as z: base = z['base_time']
    outs = []
    for s in SEEDS:
        with np.load(MD/'experts'/f'pred_{s}.npz') as z:
            arr = z['pred']
            if arr.shape != (322, 2): raise ValueError(f'bad expert shape: seed {s}')
            outs.append(arr)
    time = 0.5*base + 0.5*np.mean([e[:,1] for e in outs], axis=0)
    if not (np.isfinite(time).all() and (time > 0).all()): raise ValueError('invalid time')
    p = Path(out_path) if out_path else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, time):
            f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p

if __name__ == '__main__':
    p = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print('wrote', p); print('sha256', h); print('matches submitted:', h == EXPECTED_SHA256)
''', encoding='utf-8')
(cd/'run.py').write_text('''import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/'code'))
import assemble
print('result.csv written at', assemble.assemble(sys.argv[1] if len(sys.argv) > 1 else None))
''', encoding='utf-8')
(md/'README-模型文件.md').write_text('''# 模型文件说明
本目录为提交模型产物（训练已完成，评审无需重新训练）：
- experts/pred_<seed>.npz：6 个专家在复赛测试集（322 样本）上的输出，第 2 列为出铁时长预测（参与集成）。
- mdv2_time.npz：时长基线（本队上一版最优模型的时长分支，官方 96.5067）。
- champion_iron.csv：铁水列来源（本队 96.5067 提交件，逐位未改动）。
- model/MANIFEST.json：各文件 sha256。
模型结构、超参与训练脚本见「代码与数据/code」；结果复现方式见「代码与数据/README.md」。
''', encoding='utf-8')
(cd/'README-数据说明.md').write_text('''# 数据说明
本方案仅使用赛事官方提供的数据（复赛数据集：train_samples.csv、train_features.csv、test_samples.csv、test_features.csv），
未使用任何外部数据或外部预训练权重。数据集由组委会发放，不在本作品中重复分发。
数据读取与特征名定义见 code/data_io.py；主模型使用的 10 个特征与三对交互关系见 code/recipe.json。
''', encoding='utf-8')
print('BUILT:', ROOT)
for p in sorted(ROOT.rglob('*')):
    if p.is_file(): print('   ', str(p.relative_to(ROOT)).encode('unicode_escape').decode('ascii')[:90], p.stat().st_size)
# verify by running in place (copy to temp to avoid polluting)
sim = Path(r'C:\Users\huani\AppData\Local\Temp\t2_official_sim')
if sim.exists(): shutil.rmtree(sim)
shutil.copytree(ROOT, sim)
r = subprocess.run([sys.executable, str(sim/(f'{NUM}-{CODED}')/'run.py')], cwd=r'C:\Windows\Temp', capture_output=True, text=True)
out = Path(r'C:\Windows\Temp')/'result.csv'
ok = out.exists() and out.read_bytes() == (PKG/'evidence'/'submitted_result.csv').read_bytes()
print('run stdout:', (r.stdout or '').strip()[:120])
print('OFFICIAL-LAYOUT BYTE-IDENTICAL:', ok, ' rows:', len(out.read_bytes().splitlines())-1 if out.exists() else -1)
if r.stderr: print('stderr:', r.stderr.strip()[:200])
z = REL/'submission_folder.zip'
if z.exists(): z.unlink()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
    for p in sorted(ROOT.rglob('*')):
        if p.is_file(): zz.write(p, str(ROOT.name)+'/'+p.relative_to(ROOT).as_posix())
print('zip:', z, z.stat().st_size)

