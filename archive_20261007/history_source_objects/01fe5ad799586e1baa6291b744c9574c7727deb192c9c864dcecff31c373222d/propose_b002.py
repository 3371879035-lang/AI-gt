"""Feedback-authored change to residual learning, with explicit controls."""
from pathlib import Path
import copy
import json
import runner
ROOT=Path(__file__).resolve().parent

def main():
    original=runner.read(ROOT/"proposals/B001.json")
    byid={e["experiment_id"]:e for e in original["experiments"]}
    observed=[e["experiment_id"] for e in original["experiments"]]
    specs=[
        ("B002_att_random","B001_attention3",False,.01,3),
        ("B002_att_zero_aux","B001_attention3",True,.01,3),
        ("B002_att_zero_task0","B001_attention0",True,0.,0),
        ("B002_att_zero_task3","B001_attention3",True,0.,3),
        ("B002_pc_random","B001_pc3",False,.02,3),
        ("B002_pc_zero_aux","B001_pc3",True,.02,3),
        ("B002_pc_zero_task0","B001_pc0",True,0.,0),
        ("B002_pc_zero_task3","B001_pc3",True,0.,3),
    ]
    experiments=[]
    for i,(eid,origin,zero,aux,steps) in enumerate(specs):
        e=copy.deepcopy(byid[origin]);e["experiment_id"]=eid
        e["config"].update(zero_init_output=zero,residual_offset="zero",evaluate_epoch_zero=True,aux_weight=aux,pc_steps=steps)
        e["observed_history_ids"]=observed;e["experiment_order"]=9+i
        e["hypothesis"]="B001 same-checkpoint PC updates sometimes help, but complete residual mapping loses to parent and select error worsens while reconstruction improves. Separate zero-start residual learning from reconstruction interference."
        e["structural_edit"]=f"zero_residual_offset + output_zero_init={zero}; task_aux={aux}; PC_steps={steps}; matched controls retained"
        e["mechanism_parent_experiment"]=origin
        experiments.append(e)
    path=ROOT/"proposals/B002.json"
    proposal={"batch":"B002","evidence":"B001 54 paired development results and complete selected curves",
              "change_reason":"learning mechanism pivot; not wider/deeper parameter sweep",
              "experiments":experiments}
    if path.exists() and runner.read(path)!=proposal:raise ValueError("Existing B002 proposal differs")
    runner.save(path,proposal)
    print(json.dumps(runner.queue(path),ensure_ascii=False,indent=2))

if __name__=="__main__":main()
