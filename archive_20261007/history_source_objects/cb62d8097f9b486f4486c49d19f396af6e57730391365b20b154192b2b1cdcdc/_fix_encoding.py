from pathlib import Path
import re
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程")
fixed=0
for p in N.rglob("*.py"):
    t=p.read_text(encoding="utf-8"); o=t
    # 给 subprocess.run(capture_output=True, text=True) 补 UTF-8 解码
    t=t.replace("subprocess.run(cmd, capture_output=True, text=True)",
                'subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")')
    t=t.replace("subprocess.run(cmd,capture_output=True,text=True)",
                'subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")')
    t=t.replace("subprocess.run([str(c) for c in cmd],capture_output=True,text=True,timeout=timeout)",
                'subprocess.run([str(c) for c in cmd],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=timeout)')
    t=t.replace('capture_output=True,text=True)','capture_output=True,text=True,encoding="utf-8",errors="replace")')
    if t!=o: p.write_text(t,encoding="utf-8"); fixed+=1; print("  已修:",p.relative_to(N))
print("共修",fixed,"个文件")
