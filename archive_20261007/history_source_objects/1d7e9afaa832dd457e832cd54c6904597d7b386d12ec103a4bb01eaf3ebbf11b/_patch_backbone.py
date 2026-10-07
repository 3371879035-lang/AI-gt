from pathlib import Path
import re
src = Path(r"Z:\research\dist_ext\distribution_ext.py"); dst = Path(r"Z:\research\dist_ext\distribution_backbone.py")
t = src.read_text(encoding="utf-8")
# add a zero-initialised diagonal multiplicative gate (start = identity, so the baseline is unchanged at init)
t2, n1 = re.subn(r"(self\.input_bias=nn\.Parameter\(torch\.zeros\(channels,w\)\))",
                 r"\1\n            self.mul_gate=nn.Parameter(torch.zeros(w))", t, count=1)
t3, n2 = re.subn(r"(h=torch\.nn\.functional\.gelu\(a\[:,:,None\]\*self\.input_weight\+self\.input_bias\))",
                 r"\1\n            h=h*(1.0+self.mul_gate)[None,None,:]", t2, count=1)
dst.write_text(t3, encoding="utf-8")
import py_compile; py_compile.compile(str(dst), doraise=True)
print("backbone patch hits:", n1, n2)
