import json
r=json.load(open(r"Z:\research\iron_blend_results.json"))
for e in r:
    if e["cand"].startswith(("ironT","iron9","iron5/xpool","iron7/xf_small")):
        ac=e["aligned_consistent"]; ab=e["aligned_best"]
        print("%-28s consistent:%s"%(e["cand"], json.dumps(ac) if ac else "none (best %s)"%json.dumps(ab)))