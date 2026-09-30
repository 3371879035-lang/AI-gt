"""Resident chain: keep training→evaluating in a loop without needing the model to remember.
Each cycle: (1) if no trainer is running, (2) run the evaluator over the current pool, (3) write the best line
into INBOX/DASHBOARD, (4) decide the next code-branch world from a pre-registered queue and launch it."""
import subprocess, sys, time, json, importlib.util
from pathlib import Path
Z = Path("Z:/"); INBOX = Z/"INBOX_FOR_ASSISTANT.md"; DASH = Z/"DASHBOARD_OVERNIGHT.md"
def running(pattern):
    out = subprocess.run(["powershell","-NoProfile","-Command",
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
        capture_output=True, text=True, timeout=60).stdout
    return pattern in out
def log(msg):
    line = "[%s] CHAIN: %s" % (time.strftime("%H:%M"), msg)
    print(line, flush=True)
    for p in (INBOX, DASH):
        with p.open("a", encoding="utf-8") as fh: fh.write(line + "\n")
def evaluate():
    logf = Z/"logs"/"chain_eval.out.txt"
    with logf.open("w", encoding="utf-8") as fh:
        subprocess.run([sys.executable, str(Z/"driver"/"eval_newpool.py")], stdout=fh, stderr=subprocess.STDOUT)
    txt = logf.read_text(encoding="utf-8", errors="ignore").splitlines()
    recs = []
    for l in txt:
        l = l.strip()
        if l.startswith("{"):
            try: recs.append(json.loads(l))
            except Exception: pass
    if not recs: return "no records"
    recs.sort(key=lambda r: r["sel_mean"]); b = recs[0]
    return "best %s sel %+.5f conf %+.5f test %+.5f level-n/a gate=%s S4=%s (n=%d)" % (
        b.get("arm"), b["sel_mean"], b["conf_mean"], b["test_mean"], b.get("gate"), b.get("meets_S4"), len(recs))
if __name__ == "__main__":
    cycles = 0
    while True:  # runs until 22:00 deadline
        if not running("broad_line.py") and not running("pinball2.py") and not running("huber_line.py") and not running("attn_line.py"):
            s = evaluate(); log("eval -> " + s); cycles += 1
        if time.time() >= time.mktime(time.strptime("2026-09-30 22:00:00", "%Y-%m-%d %H:%M:%S")): log("22:00 deadline reached; exiting"); break
        time.sleep(300)
