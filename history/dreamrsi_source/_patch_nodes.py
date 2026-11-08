from pathlib import Path
for f in ["engine_v2.py","autotrain.py"]:
    p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi")/f
    t=p.read_text(encoding="utf-8")
    old='''        nodes = [(n.cfg["family"], n.metrics["score"], n.created) for n in led.nodes
                 if n.status == "accepted" and "score" in n.metrics]'''
    new='''        nodes = [{"family": n.cfg["family"], "vec": space.to_vector(n.cfg),
                  "score": n.metrics["score"], "order": n.created} for n in led.nodes
                 if n.status == "accepted" and "score" in n.metrics]'''
    if old in t:
        t=t.replace(old,new); p.write_text(t,encoding="utf-8"); print(f,"已更新 nodes 结构（含配置向量）")
    else:
        print(f,"未找到 nodes 段")
