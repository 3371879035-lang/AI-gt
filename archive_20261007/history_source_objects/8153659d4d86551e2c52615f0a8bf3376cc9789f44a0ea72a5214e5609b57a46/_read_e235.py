import json,glob
for q in sorted(glob.glob(r"D:\AI+钢铁2\research\20261002_until22\results\E235_WarmExpertSharpness__dev*.json")):
    d=json.load(open(q,encoding="utf-8"))
    print("==",q.split("\\")[-1])
    print(json.dumps(d,ensure_ascii=False)[:1400])
    print()