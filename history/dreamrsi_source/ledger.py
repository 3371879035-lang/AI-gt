"""发现树账本：节点、去重、前沿、停滞统计。"""
from __future__ import annotations
import json, time
from dataclasses import dataclass, field, asdict
from pathlib import Path

@dataclass
class Node:
    node_id: str
    cfg: dict
    parent_id: str | None = None
    batch: int = 0
    hypothesis: str = ""
    status: str = "unknown"          # accepted / rejected / unknown
    reason: str = ""
    metrics: dict = field(default_factory=dict)   # iron/time/score/world_*
    cost: float = 0.0
    wall: float = 0.0
    novelty: float = 0.0
    depth: int = 0
    created: float = field(default_factory=time.time)

class Ledger:
    def __init__(self, path: str | Path | None = None):
        self.nodes: list[Node] = []
        self.path = Path(path) if path else None
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.nodes.append(Node(**json.loads(line)))

    def add(self, node: Node):
        self.nodes.append(node)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(node), ensure_ascii=False) + "\n")

    def keys(self) -> set[str]:
        from .space import key
        return {key(n.cfg) for n in self.nodes}

    def is_duplicate(self, cfg: dict) -> bool:
        from .space import key
        return key(cfg) in self.keys()

    def frontier(self) -> dict:
        best = {"score": -1e9}
        for n in self.nodes:
            s = n.metrics.get("score")
            if s is not None and s > best["score"]:
                best = {"score": s, "node_id": n.node_id, "cfg": n.cfg, "metrics": n.metrics}
        return best

    def batch_best(self, batch: int) -> float:
        vals = [n.metrics.get("score", -1e9) for n in self.nodes if n.batch == batch]
        return max(vals) if vals else -1e9

    def stall_count(self) -> int:
        """连续多少个 batch 没有刷新前沿（用于 RRSI 停滞检测）。"""
        batches = sorted({n.batch for n in self.nodes})
        if not batches:
            return 0
        best, stall = -1e9, 0
        for b in batches:
            cur = self.batch_best(b)
            if cur > best + 1e-9:
                best, stall = cur, 0
            else:
                stall += 1
        return stall

    def family_stats(self) -> dict:
        stats = {}
        for n in self.nodes:
            f = n.cfg.get("family") or (n.cfg.get("iron") or {}).get("family") or "unknown"
            s = stats.setdefault(f, {"n": 0, "best": -1e9})
            s["n"] += 1
            s["best"] = max(s["best"], n.metrics.get("score", -1e9))
        return stats

    def to_json(self) -> str:
        return json.dumps([asdict(n) for n in self.nodes], ensure_ascii=False, indent=1)