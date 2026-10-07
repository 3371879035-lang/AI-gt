from pathlib import Path
# 1) verify the two kernel lines really carry the corrected predicate
for n in ("iron_line.py","time_kernel_line.py"):
    t = (Path(r"Z:\driver")/n).read_text(encoding="utf-8")
    print(n, "level+baseline predicate:", 'abs(float(level)) < 0.01' in t, '| baseline predicate:', 'v20y_pipeline' in t)
# 2) fix the BOOKKEEPER path: supervisor may only write READY for true-parent, level-neutral passes
p = Path(r"Z:\driver\supervise_overnight.ps1"); s = p.read_text(encoding="utf-8")
old = "$g = @($recs | Where-Object { $_.gate })"
new = "$g = @($recs | Where-Object { $_.gate -and $_.baseline -eq 'v20y_pipeline' -and ($_.PSObject.Properties.Name -contains 'level') -and [math]::Abs([double]$_.level) -lt 0.01 })"
if old in s:
    s = s.replace(old, new, 1); p.write_text(s, encoding="utf-8"); print("supervisor READY filter patched")
else:
    print("supervisor anchor not found (already patched?)")
