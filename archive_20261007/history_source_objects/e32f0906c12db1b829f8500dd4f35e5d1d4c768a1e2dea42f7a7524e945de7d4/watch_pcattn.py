import subprocess, sys, time, json
from pathlib import Path
Z = Path("Z:/"); INBOX = Z/"INBOX_FOR_ASSISTANT.md"; LOGS = Z/"logs"
def running():
    out = subprocess.run(["powershell","-NoProfile","-Command",
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
        capture_output=True, text=True, timeout=60).stdout
    return "pc_attention.py" in out
t0 = time.time()
while running() and time.time() - t0 < 6*3600:
    time.sleep(60)
lines = []
for p in sorted(LOGS.glob("pcA_*.out.txt")):
    txt = [l for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if "pooled" in l]
    if txt: lines.append("%s :: %s" % (p.stem, txt[-1]))
msg = "[%s] PC+ATTENTION finished: %s" % (time.strftime("%H:%M"), " | ".join(lines) if lines else "no result lines")
with INBOX.open("a", encoding="utf-8") as fh: fh.write(msg + "\n")
print(msg, flush=True)
