from pathlib import Path
import re
# engine -> wall-clock deadline 22:00
e = Path(r"Z:\driver\dream_engine.py"); t = e.read_text(encoding="utf-8")
t, n1 = re.subn(r'BUDGET_H = float\(os\.environ\.get\("DREAM_HOURS", "4"\)\)',
    'DEADLINE = time.mktime(time.strptime("2026-09-30 22:00:00", "%Y-%m-%d %H:%M:%S"))', t)
t, n2 = re.subn(r'while \(time\.time\(\) - t_start\) / 3600\.0 < BUDGET_H:',
    'while time.time() < DEADLINE:', t)
e.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(e), doraise=True)
# chain -> deadline 22:00 instead of 20 cycles
c = Path(r"Z:\driver\resident_chain.py"); s = c.read_text(encoding="utf-8")
s, n3 = re.subn(r'if cycles >= 20: log\("cycle budget reached; exiting"\); break',
    'if time.time() >= time.mktime(time.strptime("2026-09-30 22:00:00", "%Y-%m-%d %H:%M:%S")): log("22:00 deadline reached; exiting"); break', s)
s, n4 = re.subn(r'while True:', 'while True:  # runs until 22:00 deadline', s, count=1)
c.write_text(s, encoding="utf-8")
import py_compile; py_compile.compile(str(c), doraise=True)
print("patched: engine deadline=%d chain deadline=%d" % (n1 + n2, n3 + n4))
