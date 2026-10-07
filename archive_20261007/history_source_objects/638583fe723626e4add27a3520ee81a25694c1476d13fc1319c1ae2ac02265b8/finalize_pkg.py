import shutil, hashlib, zipfile, json
from pathlib import Path
PKG=Path(r'D:\AI+钢铁\T2_code_submission'); R=Path(r'D:\AI+钢铁\repro_repo')
ev=PKG/'evidence'/'iron_chain'; ev.mkdir(parents=True, exist_ok=True)
cands = {
 'V20Y_Iron2p5_V18E_Time_submission.zip': R/'work'/'v20y_final_20260926'/'submission'/'submission.zip',
 'V19A_Iron_V18E_Time_result.csv':        R/'work'/'v19a_iron_v18e_time_20260926'/'result.csv',
 'V18E_direction68_1p5x_result.csv':      R/'work'/'v18e_direction_1p5x_20260925'/'result.csv',
 'V18D_cat_bag_combo_result.csv':         R/'work'/'v18d_cat_bag_combo_20260925'/'result.csv',
 'V17_bagged_latent_result.csv':          R/'work'/'v17_bagged_latent_20260925'/'result.csv',
}
got=[]
for name,src in cands.items():
    if src.exists():
        shutil.copy2(src, ev/name); got.append(name)
    else:
        print('   (not present locally, skipped):', name)
(ev/'README.md').write_text('''# 铁水列来源链（本队自有产物）
本次提交的铁水列 = 冠军 ProductAugmented_322 的铁水列 = V20Y 的铁水列（逐位未改）。
本目录收齐上游提交件，便于评审核对来源：
- V20Y_Iron2p5_V18E_Time_submission.zip（官方 96.4786，铁水列的直接来源）
- V19A_Iron_V18E_Time_result.csv、V18E_direction_1p5x_result.csv、V18D_cat_bag_combo_result.csv、V17_bagged_latent_result.csv
  （V20Y 的铁水 = V18E + 2.5×(V19A − V18E)，再往前为 V17 → V18D 的方向外推）

对照方式：`model/champion_iron.csv` 的 pred_tap_iron 列应与 ProductAugmented 提交件一致；
冠军件在 evidence/ 之外的发布目录中亦可核对（其 sha256 已在 SUBMISSION_LEDGER 记录）。
''', encoding='utf-8')
zpath=Path(r'D:\AI+钢铁\求放过_T2_code_submission_20260928.zip')
if zpath.exists(): zpath.unlink()
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:
            z.write(p, ('T2_code_submission/'+p.relative_to(PKG).as_posix()))
print('zip:', zpath, zpath.stat().st_size, 'files:', len(zipfile.ZipFile(zpath).namelist()))
print('chain files included:', got)
