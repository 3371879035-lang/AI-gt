"""Small, persistent, history-driven Dream-RSI-style controller.

This is an exploration controller, not a claim of nested OOF or a full
Dream-RSI implementation.  It only learns from rewards that a worker has
actually returned.  Unknown actions never receive an invented score.
"""
from __future__ import annotations
import copy, hashlib, json, random
from pathlib import Path
from typing import Any
import numpy as np

STATUS = "single_selection_oof"

def canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def sha_obj(x: Any) -> str:
    return hashlib.sha256(canon(x).encode("utf-8")).hexdigest()

def corrected_wmape(pred: np.ndarray, true_y: np.ndarray) -> np.ndarray:
    """WMAPE with the true-y denominator (never a prediction denominator)."""
    pred = np.asarray(pred, dtype=np.float64)
    true_y = np.asarray(true_y, dtype=np.float64)
    if pred.shape != true_y.shape or pred.ndim != 2:
        raise ValueError("pred/true_y shape")
    den = np.maximum(np.abs(true_y).sum(axis=0), 1e-12)
    return np.abs(pred - true_y).sum(axis=0) / den

class FeedbackController:
    """Stateful ranker whose next proposals depend on every observed row."""
    def __init__(self, n_inputs: int = 22, channels: int = 12,
                 seed: int = 20261005, state: dict | None = None):
        self.n_inputs, self.channels = int(n_inputs), int(channels)
        if state is None:
            self.state = {"version": 1, "status": STATUS, "step": 0,
                          "observations": [], "rng_seed": int(seed),
                          "rank_w": [0.0, 0.0, 0.0, 0.0]}
            self.rng = np.random.default_rng(seed)
        else:
            self.state = copy.deepcopy(state)
            if self.state.get("status") != STATUS:
                raise ValueError("state status")
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = copy.deepcopy(self.state["rng_state"])
        self._sync_hash()

    def _sync_hash(self) -> None:
        body = {k: v for k, v in self.state.items() if k not in ("state_sha256", "rng_state")}
        self.state["state_sha256"] = sha_obj(body)

    def state_hash(self) -> str:
        return str(self.state["state_sha256"])

    def _feature(self, spec: dict) -> np.ndarray:
        a = np.asarray(spec["alpha_init"], dtype=np.float64)
        return np.asarray([float(spec["top_k"]), float(spec["head_width"]),
                           float(np.mean(np.abs(a))), float(np.std(a))], dtype=np.float64)

    def _utility(self, row: dict) -> float:
        # Both targets matter; lower corrected WMAPE is better.
        if not row.get("observed", False) or row.get("gain") is None:
            return float("-inf")
        g = np.asarray(row.get("gain", [0.0, 0.0]), dtype=np.float64)
        return float(np.mean(g))

    def propose(self, segment: int, count: int = 3) -> list[dict]:
        before = self.state_hash()
        hist = list(self.state["observations"])
        elite = sorted(hist, key=self._utility, reverse=True)[: max(1, min(3, len(hist)))]
        rank_w = np.asarray(self.state.get("rank_w", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        out = []
        seen = set()
        for j in range(int(count)):
            if elite:
                base = elite[j % len(elite)]["spec"]
                a = np.asarray(base["alpha_init"], dtype=np.float64).copy()
                # Feedback-driven exploitation plus a small exploratory branch.
                a *= (1.0 + 0.05 * np.tanh(rank_w[2]))
                a += self.rng.normal(0.0, (0.25 if j else 0.12) / (1.0 + abs(rank_w[3])), size=a.shape)
                top_k = int(np.clip(int(base.get("top_k", 4)) + int(np.sign(rank_w[0])) * (j % 2)
                                    + int(self.rng.choice([-1, 0, 1])), 2, 6))
                width = int(base.get("head_width", 64)) if j == 0 else int(self.rng.choice([32, 64, 96]))
            else:
                a = self.rng.normal(0.0, 0.35, size=(self.n_inputs, self.channels))
                top_k, width = int(self.rng.choice([2, 4, 6])), int(self.rng.choice([32, 64, 96]))
            spec = {"channels": self.channels, "top_k": top_k, "head_width": width,
                    "alpha_init": np.asarray(a, dtype=np.float32).round(7).tolist(),
                    "proposal_mode": "feedback_mutation" if elite else "seed_exploration"}
            action_id = sha_obj({"status": STATUS, "segment": int(segment), "slot": j,
                                 "state_before": before, "spec": spec})
            if action_id in seen or any(x["action_id"] == action_id for x in hist):
                spec["alpha_init"][0][0] += (j + 1) * 1e-5
                action_id = sha_obj({"status": STATUS, "segment": int(segment), "slot": j,
                                     "state_before": before, "spec": spec})
            seen.add(action_id)
            out.append({"status": STATUS, "segment": int(segment), "slot": j,
                        "action_id": action_id, "state_before": before, "spec": spec})
        return out

    def observe(self, rows: list[dict], segment: int) -> None:
        # Every completed row is appended, including failures; no unobserved score is made up.
        for row in rows:
            if row.get("status") != STATUS:
                raise ValueError("only single_selection_oof rows may be recorded")
            self.state["observations"].append(copy.deepcopy(row))
        # Pairwise ranker update from all observations currently available.
        obs = self.state["observations"]
        if len(obs) >= 2:
            w = np.zeros(4, dtype=np.float64)
            ranked = [r for r in obs if r.get("observed", False) and r.get("gain") is not None]
            for i in range(len(ranked)):
                for k in range(i):
                    ui, uk = self._utility(ranked[i]), self._utility(ranked[k])
                    d = self._feature(ranked[i]["spec"]) - self._feature(ranked[k]["spec"])
                    w += d if ui >= uk else -d
            w /= max(1, len(obs) * (len(obs) - 1) // 2)
            self.state["rank_w"] = w.tolist()
        self.state["step"] = int(segment) + 1
        self.state["last_observed_action_ids"] = [str(r["action_id"]) for r in rows]
        self.state["rng_state"] = copy.deepcopy(self.rng.bit_generator.state)
        self._sync_hash()

    def save(self, path: str | Path) -> None:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        self.state["rng_state"] = copy.deepcopy(self.rng.bit_generator.state)
        self._sync_hash()
        p.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FeedbackController":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(n_inputs=22, channels=12, state=state)
