from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable
import json


@dataclass(frozen=True)
class EditRecord:
    round_index: int
    components: tuple[str, ...]
    hypothesis: str
    recipe_fingerprint: str
    gain: float
    cost: float
    accepted: bool
    verdict: str = ""

    def __post_init__(self):
        object.__setattr__(self, "components", tuple(self.components))


@dataclass(frozen=True)
class ExplorationDirective:
    stalled: bool
    tried: tuple[str, ...]
    untried: tuple[str, ...]
    suggested: tuple[str, ...]


def edit_budget(round_index: int, stalled: bool) -> int:
    base = max(1, 4 - min(max(round_index, 0) // 4, 3))
    return min(6, base + (2 if stalled else 0))


class History:
    def __init__(self, stall_window: int = 4, practical_floor: float = 0.001):
        if stall_window < 1:
            raise ValueError("stall_window must be >=1")
        self.stall_window = int(stall_window)
        self.practical_floor = float(practical_floor)
        self.records: list[EditRecord] = []

    def append(self, record: EditRecord) -> None:
        self.records.append(record)

    def is_stalled(self) -> bool:
        if len(self.records) < self.stall_window:
            return False
        tail = self.records[-self.stall_window:]
        return all((not r.accepted) or r.gain < self.practical_floor for r in tail)

    def exploration(self, components: Iterable[str]) -> ExplorationDirective:
        universe=tuple(dict.fromkeys(str(x) for x in components))
        tried_set={c for r in self.records for c in r.components}
        tried=tuple(c for c in universe if c in tried_set)
        untried=tuple(c for c in universe if c not in tried_set)
        stalled=self.is_stalled()
        if stalled and untried:
            suggested=untried
        else:
            wins=[]
            for r in reversed(self.records):
                if r.accepted and r.gain >= self.practical_floor:
                    for c in r.components:
                        if c in universe and c not in wins:
                            wins.append(c)
            suggested=tuple(wins)+tuple(c for c in universe if c not in wins)
        return ExplorationDirective(stalled,tried,untried,suggested)

    def prune_set(self, min_trials: int = 3) -> set[str]:
        by: dict[str,list[EditRecord]]={}
        for r in self.records:
            for c in r.components:
                by.setdefault(c,[]).append(r)
        pruned=set()
        for c,rs in by.items():
            if len(rs) < min_trials:
                continue
            if any(r.accepted and r.gain >= self.practical_floor for r in rs[-self.stall_window:]):
                continue
            if all((not r.accepted) or r.gain < self.practical_floor for r in rs[-min_trials:]):
                pruned.add(c)
        return pruned

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(asdict(r),sort_keys=True) for r in self.records)

    @classmethod
    def from_jsonl(cls, payload: str, stall_window: int = 4, practical_floor: float = 0.001) -> "History":
        h=cls(stall_window=stall_window, practical_floor=practical_floor)
        for line in payload.splitlines():
            if not line.strip():
                continue
            d=json.loads(line)
            d["components"]=tuple(d["components"])
            h.append(EditRecord(**d))
        return h
