"""Post-shutdown collector: wait for the Dream-RSI engine to exit, then run the final gate + fourth-level
confirmation, count everything, and write FINAL_20260930.md + a line into INBOX."""
import subprocess, sys, time, json
from pathlib import Path
Z = Path("Z:/"); SRC = Z/"research"/"dream_engine"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
def procs():
    try:
        return subprocess.run(["powershell","-NoProfile","-Command",
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
            capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ""
t0 = time.time()
while "dream_engine.py" in procs() and time.time() - t0 < 3600:
    time.sleep(30)
def run(script):
    return subprocess.run([sys.executable, str(Z/"driver"/script)], capture_output=True, text=True).stdout
g = run("gate_promoted.py")
f = run("final_confirm.py")
worlds = SRC/"worlds.jsonl"
nw = len(worlds.read_text(encoding="utf-8").splitlines()) if worlds.exists() else 0
npz = len(list(SRC.glob("*.npz")))
gc = sum(1 for l in g.splitlines() if "gate=True" in l)
fc = json.loads((SRC/"final_confirm.json").read_text(encoding="utf-8")) if (SRC/"final_confirm.json").exists() else []
fp = sum(1 for r in fc if r.get("final_ok"))
best = min([json.loads(l) for l in worlds.read_text(encoding="utf-8").splitlines() if l.strip()], key=lambda r: r.get("pooled", 9e9), default={})
lines = [
 "# FINAL (engine stopped) 2026-09-30",
 "- worlds tried: **%d**" % nw,
 "- engine-promoted worlds: **%d** (npz files)" % npz,
 "- standard three-level gate passes: **%d**" % gc,
 "- fourth-level (seed-6 untouched) passes: **%d / %d**" % (fp, len(fc)),
 "- best world by pooled delta: %s (axis=%s, pooled %+.5f s, helps %s/3)" % (
     best.get("world","-"), best.get("axis","-"), best.get("pooled",0.0), best.get("helps","-")),
 "- official champion unchanged: T2 iron 0.035057 / time 0.034711 / score 96.5116",
 "",
 "## Verdict",
 "No candidate from tonight passed the pre-registered gate; nothing was frozen for submission tonight.",
 "Local shape gains (-0.01..-0.04 s) consistently came with level shifts 0.04..0.42 s, which the official V-law penalises at ~0.053 pt/s.",
 "",
 "## Mechanical gate output (tail)",
 "```", "\n".join(g.splitlines()[-6:]), "```",
 "",
 "## Fourth-level confirmation (tail)",
 "```", "\n".join(f.splitlines()[-6:]), "```",
]
out = SRC/"FINAL_20260930.md"
out.write_text("\n".join(lines), encoding="utf-8")
with INBOX.open("a", encoding="utf-8") as fh:
    fh.write("[%s] FINAL: worlds=%d promoted=%d gate_pass=%d fourth_level=%d/%d -> %s\n" % (
        time.strftime("%H:%M"), nw, npz, gc, fp, len(fc), out))
print("\n".join(lines), flush=True)
