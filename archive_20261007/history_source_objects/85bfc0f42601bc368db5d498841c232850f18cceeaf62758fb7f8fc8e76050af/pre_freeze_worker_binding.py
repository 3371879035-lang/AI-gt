from pathlib import Path
p=Path(__file__).resolve().parent/'worker.py'
s=p.read_text(encoding='utf-8')
old='save_load_exact=True,old_Iron_exact=True,elapsed_seconds='
new="save_load_exact=True,old_Iron_exact=True,selection_prediction_branch='matched_correct_support',wrong_branch_metric_reward_used=False,optimizer_tree_sha256=pk['optimizer_tree_sha256'],rng_tree_sha256=pk['rng_tree_sha256'],elapsed_seconds="
if old not in s:raise ValueError('Expected not-yet-frozen worker field')
p.write_text(s.replace(old,new),encoding='utf-8')
