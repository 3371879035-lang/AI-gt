"""Freeze the first hypothesis batch; not an autonomous parameter generator."""
from pathlib import Path
import copy
import json
import shutil
import parent_protocol as pp
import runner

ROOT=Path(__file__).resolve().parent


def main():
    x,y,ids,names,protocol=pp.load_dataset()
    group_names={
        "pressure_flow":["air_volume","cold_air_press","hot_air_press","furnace_top_press","upper_press_diff","lower_press_diff","total_press_diff","air_press_ratio"],
        "thermal":["oxygen","hot_air_temp","humidity","furnace_top_temp_avg","air_speed","furnace_throat_temp"],
        "burden":["coal_rate","gas_rate","pig","all_quality","consumption","fuel_rate","coke_rate"],
        "operation":["spout_no"]}
    groups={k:[names.tolist().index(n) for n in ns] for k,ns in group_names.items()}
    folds=[]
    for fold in ("dev0","dev1","dev2"):
        bundle=pp.get_parent_bundle(fold,kind="v16_reference",build=True)
        meta=bundle["metadata"]
        path=ROOT/"data/parents/v16_reference"/fold/meta["identity"][:20]/"predictions.npz"
        folds.append({"id":fold,"parent_path":str(path)})
    definitions=[
        ("B001_linear","linear",{},"Control: does a linear residual on the strong fold-local V16 parent explain remaining Time error?","linear residual control"),
        ("B001_t2_additive","t2_interaction",{"use_products":False},"Control for multiplicative interactions with identical capacity and seed.","remove learned products but preserve dimensions"),
        ("B001_t2_products","t2_interaction",{"use_products":True},"Learn explicit group products with honest OOF residual labels, using the structure that helped historical product models.","learned within/cross-group products"),
        ("B001_attention0","field_attention_pc",{"pc_steps":0,"dim":16,"heads":2,"depth":1,"aux_weight":.01},"Control retaining each field identity and Attention with zero state updates.","field identity Attention control"),
        ("B001_attention3","field_attention_pc",{"pc_steps":3,"dim":16,"heads":2,"depth":1,"aux_weight":.01},"Task-supervised latent updates after Attention improve residual prediction over the identical zero-step architecture.","unroll three task-supervised state updates"),
        ("B001_pc0","predictive_coding",{"pc_steps":0,"dim":12,"aux_weight":.02},"Control retaining all group fields without iterative state updates.","full group representation control"),
        ("B001_pc3","predictive_coding",{"pc_steps":3,"dim":12,"aux_weight":.02},"Non-Attention hierarchical predictive coding learns useful task-linked updates rather than optimizing reconstruction alone.","three task-supervised hierarchical state updates"),
        ("B001_experts_global","conditional_experts",{"experts":3,"gate_constant":True},"Control with learned global mixing of residual experts.","input-independent soft mixture"),
        ("B001_experts_conditional","conditional_experts",{"experts":3,"gate_constant":False},"Continuous task-trained routing can learn residual regimes without short/medium/long label bins used in failed R33.","input-conditioned continuous soft gating"),
    ]
    exps=[]
    for i,(eid,family,edit,hypothesis,structural_edit) in enumerate(definitions):
        config={"family":family,"feature_groups":groups,"max_epochs":240,"min_epochs":20,"eval_every":5,
                "patience":35,"lr":.001,"weight_decay":.01,"batch_size":128,"task_weights":[0.,1.],"aux_weight":0.}
        config.update(edit)
        exps.append({"experiment_id":eid,"parent_id":"V16_fold_local_reference_0930","parent_recipe_hash":meta["parent_recipe_hash"],
                     "protocol_hash":pp.sha(ROOT/"data/protocol.json"),"family":family,"hypothesis":hypothesis,
                     "structural_edit":structural_edit,"seeds":[26093001,26093002],"config":config,"folds":folds,
                     "claims_scope":"reused_historical_development_same_V16_parent_not_frozen_T2_or_official",
                     "observed_history_ids":[],"experiment_order":i})
    proposal={"batch":"B001","authored_by":"Codex after reproduction audit, not fixed parameter rotation",
              "data_boundary":"official train only; historical folds reused; separate confirmation reserved",
              "experiments":exps}
    dest=ROOT/"proposals/B001.json"
    if dest.exists():
        if runner.read(dest)!=proposal:raise ValueError("Immutable initial proposal already differs")
    else:runner.save(dest,proposal)
    print(json.dumps({"proposal":str(dest),"experiments":len(exps),"jobs":sum(len(e["seeds"]) for e in exps),"folds_per_job":3},indent=2))


if __name__=="__main__":main()
