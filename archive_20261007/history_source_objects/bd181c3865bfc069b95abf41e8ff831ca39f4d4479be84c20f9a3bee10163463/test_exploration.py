import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("exploration", Path(__file__).resolve().parents[1] / "exploration.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def records(name="n0", order=0, gain=.001, family="main", mechanism="m0", deps=None, **extra):
    out = []
    for seed in (1, 2):
        for split in ("f0", "f1", "f2"):
            r = {"experiment_id": name, "parent_id": "baseline", "parent_recipe_hash": "p",
                 "protocol_hash": "protocol", "source_hash": "source", "recipe_hash": name,
                 "family": family, "seed": seed, "split": split, "expected_splits": ["f0", "f1", "f2"],
                 "status": "completed", "protocol_valid": True,
                 "metrics": {"metric_name": "wmape_time", "direction": "lower", "unit": "fraction",
                             "train": .02, "select": .03, "test": .04-gain, "parent_test": .04},
                 "compute_cost": {"wall_seconds": 1.0}, "structural_edit": "new task objective",
                 "hypothesis": "Task-specific latent correction helps", "mechanism_id": mechanism,
                 "observed_history_ids": deps or [], "experiment_order": order,
                 "estimated_cost_seconds": 6.0, "selected_epochs": 5}
            r.update(extra)
            out.append(r)
    return out


def full_records(name="n0", weights=(1, 1), iron=.07, time=.03):
    rs = records(name, gain=.04-time)
    def full(i, t):
        return {"wmape_iron": i, "wmape_time": t, "score": 100 * (1 - (i + t) / 2)}
    for r in rs:
        r["task_weights"] = list(weights)
        r["metrics"].update(train_full=full(.02,.02), select_full=full(iron,time),
                            test_full=full(iron,time), parent_full=full(.04,.04),
                            score_delta_vs_same_local_parent=full(iron,time)["score"]-96.)
    return rs


class ExplorationTests(unittest.TestCase):
    def test_dual_projection_catches_iron_regression_without_changing_raw(self):
        raw = full_records()[0]
        original = copy.deepcopy(raw)
        projected = e.project_record(raw)
        self.assertEqual(raw, original)
        self.assertEqual(projected["metrics"]["metric_name"], "wmape_mean")
        self.assertAlmostEqual(projected["metrics"]["test"], .05)
        self.assertLess(projected["metrics"]["parent_test"] - projected["metrics"]["test"], 0)
        self.assertAlmostEqual(projected["metrics"]["score_delta_vs_same_local_parent"], -1.)

    def test_time_only_inherited_iron_matches_full_score_exactly(self):
        rs = [e.project_record(r) for r in full_records(weights=(0,1), iron=.04, time=.03)]
        node = e.make_nodes(rs)["nodes"][0]
        self.assertEqual(rs[0]["metrics"]["metric_name"], "wmape_time")
        self.assertTrue(rs[0]["feedback_projection"]["iron_inherited_from_parent"])
        self.assertAlmostEqual(node["score_delta_vs_same_local_parent"], 50 * node["gain"])
        self.assertAlmostEqual(node["scheduling_gain"], node["score_delta_vs_same_local_parent"] / 100)
        dual = e.make_nodes([e.project_record(r) for r in full_records("dual", iron=.04, time=.03)])["nodes"][0]
        self.assertAlmostEqual(dual["score_delta_vs_same_local_parent"], node["score_delta_vs_same_local_parent"])
        self.assertNotEqual(dual["context_id"], node["context_id"])

    def test_projection_weights_apply_to_same_weights_ablation(self):
        raw = full_records()[0]
        raw["same_weights_step_ablation"] = {
            "0": {"metrics": {"wmape_iron": .04, "wmape_time": .05}},
            "3": {"metrics": {"wmape_iron": .08, "wmape_time": .04}},
        }
        self.assertAlmostEqual(e._step3_vs0_gain(e.project_record(raw)), -.015)

    def test_loader_recovers_frozen_objective_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/"results").mkdir(); (root/"jobs").mkdir()
            raw = full_records()[0]; raw.pop("task_weights"); raw["job_id"] = "job1"
            path = root/"results"/"raw.json"
            path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            before = path.read_bytes()
            (root/"jobs"/"job1.json").write_text(json.dumps({"config":{"task_weights":[1,1]}}))
            view = e._load_records(root)[0]
            self.assertEqual(view["metrics"]["metric_name"], "wmape_mean")
            self.assertEqual(view["feedback_projection"]["raw_record_sha256"], hashlib.sha256(before).hexdigest())
            self.assertEqual(view["feedback_projection"]["weights_source"], "frozen_job")
            self.assertEqual(path.read_bytes(), before)
            (root/"jobs"/"job1.json").write_text(json.dumps({"config":{"task_weights":[0,1]}}))
            conflicted = e.project_record({**raw,"task_weights":[1,1]}, root)
            self.assertFalse(conflicted["protocol_valid"])

    def test_live_rank_projects_completed_records_and_isolates_objectives(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/"jobs").mkdir()
            history = full_records("dual_old", iron=.07,time=.03) + full_records("time_old",weights=(0,1),iron=.04,time=.039)
            paths=[]
            for order, (name,weights) in enumerate((("dual_new",[1,1]),("time_new",[0,1]))):
                job = records(name,order,mechanism=name)[0]
                job["config"]={"task_weights":weights}; job["status"]="queued"
                path = root/"jobs"/(name+".json"); path.write_text(json.dumps(job)); paths.append(path)
            p=e.seal_policy({**e.default_policy(),"cost_power":0,"novelty_weight":0})
            self.assertEqual(e.rank_pending(paths,p,history)[0].stem,"time_new")

    def test_explicit_validity(self):
        for value in (False, 1, "true", None):
            ledger = e.make_nodes(records(protocol_valid=value))
            self.assertFalse(ledger["nodes"])
            self.assertEqual(len(ledger["excluded"]), 6)

    def test_incomplete_seed_not_repeated_support(self):
        ledger = e.make_nodes(records()[:-1])
        self.assertEqual(ledger["nodes"][0]["seed_count"], 1)
        self.assertEqual(len(ledger["partial"]), 1)

    def test_duplicate_exact_count_once(self):
        rs = records()
        ledger = e.make_nodes(rs + copy.deepcopy(rs))
        self.assertEqual(ledger["duplicates_ignored"], 6)
        self.assertEqual(ledger["nodes"][0]["seed_count"], 2)

    def test_conflicting_duplicate_not_selected(self):
        rs = records()
        other = copy.deepcopy(rs[0]); other["metrics"]["test"] = .001
        ledger = e.make_nodes(rs+[other])
        self.assertEqual(ledger["nodes"][0]["seed_count"], 1)
        self.assertTrue(any("conflicting_run_identity" in x["reasons"] for x in ledger["excluded"]))

    def test_unknown_branch_has_no_reward(self):
        ledger = e.make_nodes(records()+[{"experiment_id": "future", "status": "proposed", "score": 100}])
        self.assertEqual(ledger["unknown"], [{"experiment_id": "future", "outcome": None}])
        self.assertEqual(len(ledger["nodes"]), 1)

    def test_context_differences_not_merged(self):
        rs = records("a")+records("b", parent_recipe_hash="other")
        nodes = e.make_nodes(rs)["nodes"]
        self.assertNotEqual(nodes[0]["context_id"], nodes[1]["context_id"])

    def test_ambiguous_node_identity_excluded(self):
        ledger = e.make_nodes(records()+records(source_hash="changed"))
        self.assertEqual(ledger["nodes"], [])
        self.assertTrue(any("ambiguous_node_identity" in r["reasons"] for r in ledger["excluded"]))

    def test_official_scores_never_affect_nodes(self):
        a = e.make_nodes(records(official_score=99))["nodes"][0]
        b = e.make_nodes(records(official_score=50))["nodes"][0]
        self.assertEqual(a["gain"], b["gain"])
        self.assertEqual(a["relative_gain"], b["relative_gain"])
        self.assertEqual(a["evidence_hash"], b["evidence_hash"])
        ea=e.evolve(records("a",0,official_score=99)+records("b",1,official_score=98))
        eb=e.evolve(records("a",0,official_score=1)+records("b",1,official_score=2))
        self.assertEqual(ea["policy_candidates"],eb["policy_candidates"])

    def test_retire_recipe_preserves_family(self):
        nodes = e.make_nodes(records(gain=-.001, family="attention"))["nodes"]
        state = e.mechanism_state(nodes, e.default_policy())[0]
        self.assertTrue(state["retire_latest_recipe"])
        self.assertFalse(state["family_banned"])
        self.assertTrue(state["attention_budget_preserved"])

    def test_single_complete_seed_clear_failure_can_pivot(self):
        nodes = e.make_nodes(records(gain=-.001)[:3])["nodes"]
        state = e.mechanism_state(nodes, e.default_policy())[0]
        self.assertTrue(state["retire_latest_recipe"])
        self.assertFalse(state["additional_seed_required_before_pivot"])
        self.assertFalse(state["confirmation_budget_suggested"])
        self.assertIsNone(state["step3_vs0_mean_gain"])

    def test_single_seed_mixed_folds_retain_optional_confirmation(self):
        rs = records(gain=-.001)[:3]
        rs[0]["metrics"]["test"] = .039
        state = e.mechanism_state(e.make_nodes(rs)["nodes"], e.default_policy())[0]
        self.assertFalse(state["retire_latest_recipe"])
        self.assertTrue(state["confirmation_budget_suggested"])
        self.assertFalse(state["additional_seed_required_before_pivot"])

    def test_positive_k3_k0_signal_kept_separate_from_parent_gain(self):
        rs = records(gain=-.001)[:3]
        for r in rs:
            r["same_weights_step_ablation"] = {
                "0": {"metrics": {"wmape_time": .042}},
                "1": {"metrics": {"wmape_time": .020}},
                "3": {"metrics": {"wmape_time": .041}},
            }
        state = e.mechanism_state(e.make_nodes(rs)["nodes"], e.default_policy())[0]
        self.assertFalse(state["retire_latest_recipe"])
        self.assertTrue(state["positive_mechanism_signal_recorded"])
        self.assertAlmostEqual(state["step3_vs0_mean_gain"], .001)
        # K1's best-looking outcome must not rescue negative K3 vs K0.
        for r in rs: r["same_weights_step_ablation"]["3"]["metrics"]["wmape_time"] = .043
        state = e.mechanism_state(e.make_nodes(rs)["nodes"], e.default_policy())[0]
        self.assertTrue(state["retire_latest_recipe"])
        self.assertFalse(state["positive_mechanism_signal_recorded"])

    def test_incomplete_negative_seed_does_not_become_failure(self):
        ledger = e.make_nodes(records(gain=-.001)[:2])
        self.assertFalse(ledger["nodes"])
        self.assertFalse(e.mechanism_state(ledger["nodes"], e.default_policy()))

    def test_invalid_results_not_stall_evidence(self):
        rs = records("a",gain=-.001)+records("b",order=1,gain=-.001,protocol_valid=False)
        state = e.mechanism_state(e.make_nodes(rs)["nodes"],e.default_policy())[0]
        self.assertEqual(state["nonpositive_tail"],1)
        self.assertFalse(state["retire_unchanged_mechanism"])

    def test_two_ineffective_mechanisms_retired(self):
        rs=records("a",gain=0,selected_epochs=0)+records("b",order=1,gain=0,selected_epochs=0)
        state=e.mechanism_state(e.make_nodes(rs)["nodes"],e.default_policy())[0]
        self.assertTrue(state["retire_unchanged_mechanism"])
        self.assertTrue(state["no_effect_parent_fallback"])

    def test_mutations_respect_edit_budget(self):
        p=e.default_policy();nodes=e.make_nodes(records(gain=-.001))["nodes"]
        variants=e.mutate_policies(p,nodes)
        self.assertGreater(len(variants),2)
        for v in variants:
            self.assertLessEqual(len(v["edits"]),p["edit_budget"])
            self.assertGreaterEqual(v["policy"]["attention_reserve"],.15)
            self.assertEqual(v["feedback_ids"],["n0"])

    def test_policy_object_is_not_fixed_strategy_name(self):
        p=e.default_policy();changed=e.seal_policy({**p,"novelty_weight":1.25})
        self.assertNotEqual(p["policy_id"],changed["policy_id"])
        with self.assertRaises(ValueError):e.seal_policy({**p,"attention_reserve":0})

    def test_generation_never_receives_suffix_outcomes(self):
        a=records("a",0,-.001,mechanism="ma")+records("b",1,-.001,mechanism="mb")
        b=copy.deepcopy(a)
        for r in b:
            if r["experiment_id"]=="b":r["metrics"]["test"]=-100
        ea,eb=e.evolve(a),e.evolve(b)
        self.assertEqual(ea["policy_candidates"],eb["policy_candidates"])
        self.assertEqual(ea["mutation_audit"]["generation_visible_prefix"],["a"])

    def test_first_choice_does_not_peek(self):
        nodes=e.make_nodes(records("a",0,-.01,mechanism="a")+records("b",1,.01,mechanism="b"))["nodes"]
        replay=e.replay(e.default_policy(),nodes,budget_seconds=6)
        self.assertEqual(replay["trace"][0]["node_id"],"a")
        self.assertLess(replay["trace"][0]["revealed_local_gain"],0)

    def test_ancestry_order(self):
        rs=records("a",1,mechanism="a")+records("b",0,family="attention",mechanism="b",deps=["a"])
        nodes=e.make_nodes(rs)["nodes"];r=e.replay(e.default_policy(),nodes)
        self.assertEqual([t["node_id"] for t in r["trace"]],["a","b"])

    def test_missing_parent_not_fabricated(self):
        nodes=e.make_nodes(records(deps=["unknown_parent"]))["nodes"]
        r=e.replay(e.default_policy(),nodes)
        self.assertEqual(r["trace"],[])
        self.assertIsNone(r["unknown_branch_forecast"])

    def test_mechanism_parent_dependency(self):
        rs=records("a",1,mechanism="a")+records("b",0,mechanism="b",mechanism_parent_experiment="a")
        r=e.replay(e.default_policy(),e.make_nodes(rs)["nodes"])
        self.assertEqual([t["node_id"] for t in r["trace"]],["a","b"])

    def test_proposal_critic(self):
        p={"component_edits":["objective"],"protocol_valid":True,"hypothesis":"new","mechanism_id":"new",
           "source_hash":"s","recipe_hash":"r","protocol_hash":"protocol","parent_recipe_hash":"p"}
        self.assertTrue(e.critic_proposal(p,e.default_policy(),[])["accepted"])
        p["outer_labels_for_fitting"]=True
        self.assertFalse(e.critic_proposal(p,e.default_policy(),[])["accepted"])

    def test_no_cross_context_retirement(self):
        nodes=e.make_nodes(records("a",0,-.001)+records("b",1,-.001))["nodes"]
        p={"component_edits":["objective"],"protocol_valid":True,"hypothesis":"new","mechanism_id":"m0",
           "source_hash":"s","recipe_hash":"r","protocol_hash":"different","parent_recipe_hash":"newparent"}
        self.assertTrue(e.critic_proposal(p,e.default_policy(),nodes)["accepted"])

    def test_update_does_not_repeat_same_feedback(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/"results").mkdir()
            for i,r in enumerate(records()):
                (root/"results"/f"{i}.json").write_text(json.dumps(r),encoding="utf-8")
            first=e.update(root);second=e.update(root)
            self.assertTrue(second["unchanged_no_new_records"])
            self.assertEqual(len((root/"policy_history.jsonl").read_text().splitlines()),1)
            self.assertTrue((root/"deployed_policy.json").exists())

    def test_all_results_are_local_only(self):
        result=e.evolve(records("a",0)+records("b",1))
        self.assertFalse(result["official_scores_used"])
        self.assertIsNone(result["unknown_new_model_outcomes"])
        self.assertIn("evidence_insufficient",result["independent_world_validation"])

    def test_single_seed_initial_batch_keeps_incumbent(self):
        rs=[]
        for i in range(6):
            rs.extend([r for r in records(f"n{i}",i,gain=(-1)**i*.001,mechanism=f"m{i}") if r["seed"]==1])
        result=e.evolve(rs)
        self.assertEqual(result["deployed_policy"]["policy_id"],e.default_policy()["policy_id"])
        self.assertEqual(result["deployment_status"],"incumbent_retained_insufficient_policy_evidence")

    def test_rank_pending_uses_mutable_policy_and_not_unobserved_metric(self):
        with tempfile.TemporaryDirectory() as folder:
            paths=[]
            for i,(name,cost) in enumerate([("expensive",100), ("cheap",1)]):
                job=records(name,i,mechanism=name,estimated_cost_seconds=cost)[0]
                job["status"]="queued"
                job["metrics"]["test"]=-100 if name=="expensive" else 100
                p=Path(folder)/(name+'.json');p.write_text(json.dumps(job));paths.append(p)
            low_cost=e.seal_policy({**e.default_policy(),"cost_power":0})
            high_cost=e.seal_policy({**e.default_policy(),"cost_power":1})
            self.assertEqual(e.rank_pending(paths,low_cost,[])[0].stem,"expensive")
            self.assertEqual(e.rank_pending(paths,high_cost,[])[0].stem,"cheap")

    def test_rank_pending_attention_protection_and_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            paths=[]
            for i,(name,family,deps) in enumerate([("base","main",[]),("att","attention",[]),("blocked","attention",["missing"])]):
                job=records(name,i,family=family,deps=deps)[0];job["status"]="queued"
                p=Path(folder)/(name+'.json');p.write_text(json.dumps(job));paths.append(p)
            ranked=e.rank_pending(paths,e.default_policy(),[])
            self.assertEqual(ranked[0].stem,"att")
            self.assertNotIn("blocked",[p.stem for p in ranked])


if __name__=="__main__":unittest.main()
