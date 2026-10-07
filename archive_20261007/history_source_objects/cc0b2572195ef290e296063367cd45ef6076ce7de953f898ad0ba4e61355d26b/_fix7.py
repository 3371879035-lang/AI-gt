from pathlib import Path
p=Path(r"Z:\GPU_KIT\newspaces.py"); t=p.read_text(encoding="utf-8")
t=t.replace("D='/root/autodl-tmp/kit/data'","D=Path('/root/autodl-tmp/kit/data')")
t=t.replace("import os, sys, time, csv, json","import os, sys, time, csv, json\nfrom pathlib import Path")
p.write_text(t,encoding="utf-8"); print("newspaces path fixed")