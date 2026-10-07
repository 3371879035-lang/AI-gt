from pathlib import Path
p=Path(r"Z:\GPU_KIT\ratio_deploy.py"); t=p.read_text(encoding="utf-8")
t=t.replace('base=folds["dev%d_base"][:,0]; tv_pred=folds["dev%d_base"][:,1]','base=folds["dev%d_base"%f][:,0]; tv_pred=folds["dev%d_base"%f][:,1]')
p.write_text(t,encoding="utf-8")
assert 'folds["dev%d_base"%f]' in t
print("fixed")