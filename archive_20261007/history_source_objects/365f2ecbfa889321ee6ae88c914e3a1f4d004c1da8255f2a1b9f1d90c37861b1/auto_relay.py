"""Auto-relay chain: wait for the trainer to finish, run the evaluator, write a compact status into INBOX + dashboard.
No submissions; the human/model decision stays outside."""
import subprocess, sys, time, json, re
from pathlib import Path
Z = Path("Z:/"); INBOX = Z/"INBOX_FOR_ASSISTANT.md"; DASH = Z/"DASHBOARD_OVERNIGHT.md"
def procs():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
            capture_output=True, text=True, timeout=60).stdout
        return out
    except Exception:
        return ""
t0 = time.time()
while time.time() - t0 < 4 * 3600:
    if "broad_line.py" not in procs():
        break
    time.sleep(30)
log = Z/"logs"/"eval_np5.out.txt"
with log.open("w", encoding="utf-8") as fh:
    subprocess.run([sys.executable, str(Z/"driver"/"eval_newpool.py")], stdout=fh, stderr=subprocess.STDOUT)
txt = log.read_text(encoding="utf-8", errors="ignore")
best = [l for l in txt.splitlines() if l.strip().startswith("{")]
summary = "no eval output"
if best:
    try:
        recs = [json.loads(l) for l in best]
        recs.sort(key=lambda r: r["sel_mean"])
        b = recs[0]
        summary = "best %s sel %+.5f conf %+.5f test %+.5f gate=%s S4=%s" % (
            b.get("arm"), b["sel_mean"], b["conf_mean"], b["test_mean"], b["gate"], b.get("meets_S4"))
    except Exception as e:
        summary = "parse error: %s" % str(e)[:80]
line = "[%s] AUTO-RELAY: broad training finished; eval done -> %s" % (time.strftime("%H:%M"), summary)
with INBOX.open("a", encoding="utf-8") as fh: fh.write(line + "\n")
with DASH.open("a", encoding="utf-8") as fh: fh.write("\n## " + line + "\n")
print(line, flush=True)
