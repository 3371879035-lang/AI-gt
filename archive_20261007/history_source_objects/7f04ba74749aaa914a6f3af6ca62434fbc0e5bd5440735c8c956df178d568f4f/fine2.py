"""Stage-2 fine sweep (overnight): finer grid around the winning region of stage 1, objective = shape - 60*level.
Writes the frontier to INBOX so the 30-min wake-up carries it."""
import sys, json, time
sys.path.insert(0, r"Z:\driver")
import fine_sweep as FS
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
Z = Path("Z:/"); LOGF = Z/"logs"/"fine2.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s+chr(10))
if __name__ == "__main__":
    cfgs = [(w, a, k, c) for w in (0.70,0.72,0.74,0.76,0.78) for a in (0.40,0.45,0.50,0.55) for k in (16,20,24,29) for c in ("mae","robust")]
    say("stage2 sweep: %d configs" % len(cfgs))
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(FS.run_cfg, cfgs))
    res.sort(key=lambda r: r["score"])
    for r in res[:10]:
        say("%-24s level %.4f sel %+.5f conf %+.5f test %+.5f neg %s score %+.5f" % (r["arm"], r["level"], r["sel"], r["conf"], r["test"], r["neg"], r["score"]))
    best = res[0]
    with INBOX.open("a", encoding="utf-8") as fh:
        fh.write("[%s] STAGE2 SWEEP: best=%s level=%.4f sel=%+.5f test=%+.5f neg=%s score=%+.5f" % (
            time.strftime("%H:%M"), best["arm"], best["level"], best["sel"], best["test"], best["neg"], best["score"]) + chr(10))
    (Z/"research"/"fine2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    say("STAGE2 done best=%s" % best["arm"])
