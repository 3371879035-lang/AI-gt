from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''            r=float(np.mean(fold_rewards)); rewards.append(r)
            details.append({"cfg":cfg,"reward":r,"folds":fold_rewards})'''
new='''            r=float(np.mean(fold_rewards)); rewards.append(r)
            details.append({"cfg":cfg,"reward":r,"folds":fold_rewards})
            # DreamRSI: log EVERY tested candidate (not just the generation's best) -> full replay world
            try:
                _rec={"gen":gen,"cand":ci,"reward":r,"folds":list(map(float,fold_rewards)),"cfg":cfg}
                with open(os.path.join(op,"candidates.jsonl"),"a",encoding="utf-8") as _fh:
                    _fh.write(json.dumps(_rec,ensure_ascii=False)+"\\n")
            except Exception:
                pass'''
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("full candidate logging added (replay world enrichment)")