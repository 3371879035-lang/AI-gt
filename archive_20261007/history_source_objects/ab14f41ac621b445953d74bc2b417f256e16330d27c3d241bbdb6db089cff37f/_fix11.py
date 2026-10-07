from pathlib import Path
p=Path(r"Z:\GPU_KIT\newfuncs.py"); t=p.read_text(encoding="utf-8")
t=t.replace("import os,sys,json,csv,time","import os,sys,json,csv,time\nfrom pathlib import Path")
t=t.replace("D='/root/autodl-tmp/kit/data'","D=Path('/root/autodl-tmp/kit/data')")
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("path fix OK")