import io
p=r"Z:\driver\provenance_check.py"
t=io.open(p,encoding="utf-8").read()
t=t.replace('CFGx=XF.get("CFG",{}); BASEx=XF.get("BASE",{})','CFGx=XF.get("VAR",{}); BASEx=XF.get("BASE",{})')
io.open(p,"w",encoding="utf-8").write(t)
print("patched:", 'XF.get("VAR"' in t)