from pathlib import Path
import shutil
BASE=Path(__file__).resolve().parent/'snapshots'
SRC=BASE/'research_parent_nested_20260930_1'
DST=BASE/'research_parent_nested_20260930_1_cold_replay'
if DST.exists(): raise RuntimeError('Replay target exists; refuse overwrite')
DST.mkdir()
for part in ('data','recipe'):
    shutil.copytree(SRC/part,DST/part,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
text=(SRC/'build_nested_parent.py').read_text(encoding='utf-8')
text=text.replace('research_parent_nested_20260930_1','research_parent_nested_20260930_1_cold_replay')
text=text.replace('    return str(tag), time_pred, rec','''    rec.update(curve=meta.get("curve", []), inner_curve=meta.get("inner", {}).get("curve", []),
               inner_selected_epochs=meta.get("inner", {}).get("selected_epochs"),
               final_model_state_sha256=meta.get("model_state_sha256"),
               train_predictions_sha256=sha_bytes(meta["train_predictions"]))
    task_dir=ROOT/"expert_receipts"/str(tag)
    task_dir.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(task_dir/"arrays.npz", fit_idx=fit_idx, eval_idx=eval_idx,
        eval_time=time_pred, train_predictions=meta["train_predictions"])
    (task_dir/"receipt.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    return str(tag), time_pred, rec''')
text=text.replace('        "inner": [], "outer_member_fit_index_sha256": sha_bytes(outer_tr),','        "expert_fit_receipts": sorted(receipts,key=lambda r:r["tag"]),\n        "inner": [], "outer_member_fit_index_sha256": sha_bytes(outer_tr),')
text=text.replace('if p.is_file() and p.name != "manifest.json" and p.name not in {"build.log", "build.err.log"}', 'if p.is_file() and p.name != "manifest.json" and p.suffix not in {".log", ".pyc"} and "__pycache__" not in p.parts')
text=text.replace('"Build outputs are deterministic and receipts record all fit/eval index hashes; no second full refit was launched automatically."','"Independent repeat of first snapshot; array equality report generated separately after completion."')
(DST/'build_nested_parent.py').write_text(text,encoding='utf-8')
print(DST)
