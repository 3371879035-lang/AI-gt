from pathlib import Path
p = Path(r"Z:\driver\shape_stack.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
out = []
for ln in lines:
    if "newpool" in ln and "glob.glob" in ln:
        out.append('for p in glob.glob(str(Z/"research"/"newpool"/"pool") + "/*.npz"):\n')
    elif "dream_worlds" in ln and "glob.glob" in ln:
        out.append('for p in glob.glob(str(Z/"research"/"dream_worlds"/"pool") + "/*.npz"):\n')
    else:
        out.append(ln)
p.write_text("".join(out), encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("fixed by line replacement")
