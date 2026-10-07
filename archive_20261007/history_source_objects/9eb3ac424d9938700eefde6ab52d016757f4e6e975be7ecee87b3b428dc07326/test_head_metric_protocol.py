"""Pure synthetic artifact tests; no real FIT, model load, optimization or metrics."""
from pathlib import Path
import copy
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import head_metric as metric


class SyntheticArchive:
    def __init__(self, root):
        self.root = Path(root)
        self.labels = set()
        self.label_access = []
        self.sessionpath = self.root / "METRIC_SESSION.json"
        self.sources = {name: metric.common.sha(Path(metric.__file__).parent / name)
                        for name in ("head_metric.py", "head_common.py")}
        self.old_sources = {"old_source.py": "synthetic_old_source_hash"}
        self.ids = np.array(["synthetic_query_a", "synthetic_query_b"])
        self.parent = np.array([[10., 104.], [20., 204.]])
        self.truth = np.array([[10., 100.], [20., 200.]])
        self.runtimepath = self.root / "HEAD_RUNTIME.json"
        self.jobs, self.origins, self.runtime_origins, self.metric_labels = [], [], [], {}
        for fold in ("dev0", "dev1", "dev2"):
            origin = {"fold": fold}
            labelpath = self.root / (fold + "_old_context.npz")
            self.npz(labelpath, fit_x=np.array([[1.], [2.]]), fit_y=np.array([[8., 80.], [9., 90.]]),
                     fit_ids=np.array(["synthetic_fit_a", "synthetic_fit_b"]), fit_idx=np.array([3, 5]),
                     query_x=np.array([[3.], [4.]]), query_ids=self.ids, names=np.array(["synthetic_feature"]),
                     query_parent=self.parent, selection_y=self.truth)
            self.labels.add(labelpath.resolve())
            origin.update(context_path=str(labelpath), context_sha256=metric.common.sha(labelpath))
            oldjob = self.root / (fold + "_old_job.json")
            self.json(oldjob, {"fold": fold, "stage": "inner"})
            origin.update(job_path=str(oldjob), job_sha256=metric.common.sha(oldjob))
            for stem in ("warm_checkpoint", "warm_metadata", "parent_metadata", "actual_control_model", "actual_control_curves"):
                path = self.root / (fold + "_" + stem + ".json")
                self.json(path, {"synthetic": True, "stem": stem})
                origin.update({stem + "_path": str(path), stem + "_sha256": metric.common.sha(path)})
            oldprediction = self.root / (fold + "_old_prediction.npz")
            pred = self.parent.copy(); pred[:, 1] -= 1.
            self.npz(oldprediction, query_ids=self.ids, prediction=pred, parent=self.parent)
            origin.update(actual_control_prediction_path=str(oldprediction), actual_control_prediction_sha256=metric.common.sha(oldprediction))
            oldresult = self.root / (fold + "_old_RESULT.json")
            result = dict(status="completed", stage="inner", seed=261001, job_sha256=origin["job_sha256"], source_hashes=self.old_sources)
            for stem in ("model", "prediction", "curves"):
                result[stem + "_path"] = origin["actual_control_" + stem + "_path"]
                result[stem + "_sha256"] = origin["actual_control_" + stem + "_sha256"]
            self.json(oldresult, result)
            origin.update(actual_control_RESULT_path=str(oldresult), actual_control_RESULT_sha256=metric.common.sha(oldresult))
            self.origins.append(origin)
            minimal = {k: v for k, v in origin.items() if k == "fold" or k.startswith(("warm_checkpoint_", "warm_metadata_", "parent_metadata_"))}
            self.runtime_origins.append(minimal)
            self.metric_labels[fold] = dict(path=str(labelpath), sha256=origin["context_sha256"], query_ids_sha256=metric.ids_sha(self.ids))
            for risk in metric.RISKS:
                self.job(fold, risk, minimal)
        self.runtime = dict(root=str(self.root), snapshot=str(Path(metric.__file__).parent), sources=self.sources,
                            jobs=self.jobs, job_sha256={path: metric.common.sha(path) for path in self.jobs}, origins=self.runtime_origins)
        self.json(self.runtimepath, self.runtime)
        runtimehash = metric.common.sha(self.runtimepath)
        for path in self.jobs:
            job = metric.common.read(path); resultpath = Path(job["out"]) / "RESULT.json"
            result = metric.common.read(resultpath); result["runtime_session_sha256"] = runtimehash
            self.json(resultpath, result)
        self.session = dict(schema="C063_external_inner_metric_v2", root=str(self.root), sources=self.sources,
                            training_session_path=str(self.runtimepath), training_session_sha256=runtimehash,
                            jobs=self.jobs, origins=self.origins, matched_sources=self.old_sources, metric_labels=self.metric_labels)
        self.json(self.sessionpath, self.session)

    def json(self, path, value):
        import json
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    def npz(self, path, **values):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **values)

    def job(self, fold, risk, origin):
        jid = fold + ("_scaled" if risk == metric.RISKS[0] else "_composed")
        out = self.root / "artifacts" / jid; out.mkdir(parents=True)
        fitpath, querypath = self.root / (jid + "_optimizer.npz"), self.root / (jid + "_query.npz")
        self.npz(fitpath, fit_x=np.array([[1.], [2.]]), fit_y=np.array([[8., 80.], [9., 90.]]),
                 fit_ids=np.array(["synthetic_fit_a", "synthetic_fit_b"]), fit_idx=np.array([3, 5]),
                 fit_parent=np.array([[8., 81.], [9., 91.]]), names=np.array(["synthetic_feature"]))
        self.npz(querypath, query_x=np.array([[3.], [4.]]), query_ids=self.ids, query_parent=self.parent, names=np.array(["synthetic_feature"]))
        jobpath = self.root / "jobs" / (jid + ".json")
        job = dict(id=jid, out=str(out), fold=fold, risk=risk, seed=261001, config={"risk": risk}, origin=origin,
                   optimizer_capsule=dict(path=str(fitpath), sha256=metric.common.sha(fitpath)),
                   query_capsule=dict(path=str(querypath), sha256=metric.common.sha(querypath)))
        self.json(jobpath, job); self.jobs.append(str(jobpath))
        points, curves = [], []
        for epoch in metric.EPOCHS:
            folder = out / str(epoch); folder.mkdir()
            modelpath, predictionpath, curvepath = folder / "model.bin", folder / "prediction.npz", folder / "CURVE.json"
            modelpath.write_bytes(("synthetic model epoch=" + str(epoch)).encode())
            trainingstate = folder / "train_state.pt"
            trainingstate.write_bytes(("synthetic opaque optimizer RNG state epoch=" + str(epoch)).encode())
            prediction = self.parent.copy()
            if epoch == 10: prediction[:, 1] = self.truth[:, 1] + 2.
            elif epoch == 20: prediction[:, 1] = self.truth[:, 1] - 2.
            elif epoch: prediction[:, 1] = self.truth[:, 1] + 6.
            self.npz(predictionpath, query_ids=self.ids, prediction=prediction, parent=self.parent)
            curve = dict(epoch=epoch, risk=risk, continuous_optimizer_and_RNG=True, checkpoint_predictions_without_query_targets=True)
            self.json(curvepath, curve); curves.append(curve)
            points.append(dict(epoch=epoch, model_path=str(modelpath), model_sha256=metric.common.sha(modelpath),
                               prediction_path=str(predictionpath), prediction_sha256=metric.common.sha(predictionpath),
                               curve_path=str(curvepath), curve_sha256=metric.common.sha(curvepath),
                               training_state_path=str(trainingstate), training_state_sha256=metric.common.sha(trainingstate),
                               training_state_label_free=True, saved_forward_exact=True, source_hashes=self.sources))
        manifestpath, curvespath = out / "CHECKPOINTS.json", out / "CURVES.json"
        self.json(manifestpath, dict(job_id=jid, completed_epochs=120, checkpoint_epochs=list(metric.EPOCHS), checkpoints=points))
        self.json(curvespath, curves)
        self.json(out / "RESULT.json", dict(status="completed", stage="inner_training", job_id=jid,
                  job_sha256=metric.common.sha(jobpath), source_hashes=self.sources, runtime_session_sha256="filled_after_runtime",
                  query_labels_entered_optimizer=False, outer_or_official_truth_read=False, fold=fold, risk=risk,
                  optimizer_capsule_sha256=job["optimizer_capsule"]["sha256"], query_capsule_sha256=job["query_capsule"]["sha256"],
                  checkpoint_manifest_path=str(manifestpath), checkpoint_manifest_sha256=metric.common.sha(manifestpath),
                  curves_path=str(curvespath), curves_sha256=metric.common.sha(curvespath), saved_forward_exact=True, completed_epochs=120))

    def run(self):
        original_check, original_load = metric.common.check, np.load
        def check(path, expected):
            if Path(path).resolve() in self.labels:
                self.label_access.append("hash")
                gate = self.root / "PRE_METRIC_GATE.json"
                if not gate.exists() or metric.common.read(gate)["passed"] is not True:
                    raise AssertionError("Synthetic label bytes hashed before all-job gate")
            return original_check(path, expected)
        def load(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path).resolve() in self.labels:
                self.label_access.append("load")
                if not (self.root / "PRE_METRIC_GATE.json").exists():
                    raise AssertionError("Synthetic labels opened before all-job gate")
            return original_load(path, *args, **kwargs)
        with patch.object(metric.common, "verify_metric_session", return_value=self.session, create=True), \
             patch.object(metric.common, "check", side_effect=check), patch.object(np, "load", side_effect=load):
            return metric.run(self.sessionpath)

    def change_manifest(self, index, change):
        job = metric.common.read(self.jobs[index]); out = Path(job["out"])
        result = metric.common.read(out / "RESULT.json"); manifest = metric.common.read(result["checkpoint_manifest_path"])
        change(manifest)
        self.json(result["checkpoint_manifest_path"], manifest)
        result["checkpoint_manifest_sha256"] = metric.common.sha(result["checkpoint_manifest_path"])
        self.json(out / "RESULT.json", result)


class MetricProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="synthetic_head_metric_")
        self.archive = SyntheticArchive(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_gate_precedes_truth_and_strict_tie_selection(self):
        result = self.archive.run()
        self.assertEqual(result["selected_jobs"], 6)
        self.assertEqual(len(self.archive.label_access), 6)
        gate = metric.common.read(Path(self.tmp.name) / "PRE_METRIC_GATE.json")
        self.assertEqual(gate["checkpoint_count"], 78)
        summary = metric.common.read(result["SUMMARY_path"])
        self.assertTrue(all(row["selected_epoch"] == 10 for row in summary["records"]))
        for row in summary["records"]:
            selected = metric.common.read(row["SELECTED_path"])
            self.assertEqual(selected["checkpoint"]["epoch"], 10)
            self.assertEqual(selected["checkpoint"]["source_hashes"], self.archive.sources)
            self.assertTrue(selected["checkpoint"]["training_state_label_free"])
            self.assertEqual(metric.common.sha(selected["checkpoint"]["training_state_path"]), selected["checkpoint"]["training_state_sha256"])
            self.assertEqual(selected["candidate"]["mae_time"], 2.)
            self.assertEqual(selected["actual_old_C063_control"]["mae_time"], 3.)
            self.assertEqual(selected["actual_W07_parent"]["mae_time"], 4.)
            self.assertEqual(selected["candidate"]["mae_iron"], 0.)

    def test_last_job_changed_model_rejects_before_any_label_bytes(self):
        job = metric.common.read(self.archive.jobs[-1]); result = metric.common.read(Path(job["out"]) / "RESULT.json")
        manifest = metric.common.read(result["checkpoint_manifest_path"])
        Path(manifest["checkpoints"][-1]["model_path"]).write_bytes(b"synthetic corruption")
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])
        self.assertFalse((Path(self.tmp.name) / "PRE_METRIC_GATE.json").exists())

    def test_training_state_corruption_rejects_before_any_label_bytes(self):
        job = metric.common.read(self.archive.jobs[-1]); result = metric.common.read(Path(job["out"]) / "RESULT.json")
        manifest = metric.common.read(result["checkpoint_manifest_path"])
        Path(manifest["checkpoints"][-1]["training_state_path"]).write_bytes(b"synthetic state corruption")
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])
        self.assertFalse((Path(self.tmp.name) / "PRE_METRIC_GATE.json").exists())

    def test_training_state_label_free_proof_rejects_before_labels(self):
        self.archive.change_manifest(-1, lambda m: m["checkpoints"][-1].update(training_state_label_free=False))
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])

    def test_missing_checkpoint_rejects_before_labels(self):
        self.archive.change_manifest(-1, lambda m: m["checkpoints"].pop())
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])

    def test_checkpoint_source_binding_rejects_before_labels(self):
        self.archive.change_manifest(-1, lambda m: m["checkpoints"][-1].update(source_hashes={"foreign": "source"}))
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])

    def test_changed_Iron_rejects_before_labels(self):
        def change(manifest):
            point = manifest["checkpoints"][-1]
            with np.load(point["prediction_path"], allow_pickle=False) as p: value = {k:p[k].copy() for k in p.files}
            value["prediction"][0, 0] += 1
            self.archive.npz(point["prediction_path"], **value)
            point["prediction_sha256"] = metric.common.sha(point["prediction_path"])
        self.archive.change_manifest(-1, change)
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])

    def test_old_control_model_corruption_rejects_before_labels(self):
        origin = self.archive.origins[-1]
        Path(origin["actual_control_model_path"]).write_bytes(b"synthetic old control corruption")
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])

    def test_checkpoint_epoch_curve_binding_rejects_before_labels(self):
        def change(manifest):
            point = manifest["checkpoints"][-1]
            curve = metric.common.read(point["curve_path"])
            curve["epoch"] = 110
            self.archive.json(point["curve_path"], curve)
            point["curve_sha256"] = metric.common.sha(point["curve_path"])
        self.archive.change_manifest(-1, change)
        with self.assertRaises(ValueError): self.archive.run()
        self.assertEqual(self.archive.label_access, [])

    def test_full_dual_metric_and_epoch0_exact_tie(self):
        truth = np.array([[10., 100.], [20., 200.]])
        m = metric.full_metric(truth, truth + np.array([1., 2.]))
        self.assertAlmostEqual(m["wmape_iron"], 2/30)
        self.assertAlmostEqual(m["wmape_time"], 4/300)
        self.assertAlmostEqual(m["score"], 100-50*(2/30+4/300))
        chosen, table = metric.choose_epoch(truth, [dict(epoch=e, prediction=truth.copy()) for e in metric.EPOCHS])
        self.assertEqual(chosen["epoch"], 0)
        self.assertEqual(len(table), 13)


if __name__ == "__main__":
    unittest.main()
