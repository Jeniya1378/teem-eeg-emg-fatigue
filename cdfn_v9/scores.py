"""Per-trial score container and disk cache, used by arms.emg_arm."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.scores")


@dataclass
class ScoreSet:
    """Per-trial out-of-fold scores for one model, one target, one seed."""
    name: str
    arm: str                        # "emg" | "head" | "fusion" | "control"
    target: str
    seed: int
    scores: np.ndarray              # [n_trials]
    meta: Dict = field(default_factory=dict)
    # per-trial spread across an ensemble / perturbation set, when one was run
    spread: Optional[np.ndarray] = None

    def per_subject(self, subj: np.ndarray, s) -> np.ndarray:
        return self.scores[subj == s]


class ScoreCache:
    """Disk-backed store keyed by (name, target, seed) under a data hash."""

    def __init__(self, out_dir: Path, key: str, enabled: bool = True):
        self.dir = Path(out_dir) / "score_cache"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.key = key
        self.enabled = enabled
        self.mem: Dict[str, ScoreSet] = {}
        self._file = self.dir / f"scores_{key}.pkl"
        if enabled and self._file.exists():
            try:
                with open(self._file, "rb") as fh:
                    self.mem = pickle.load(fh)
                log.info("score cache: loaded %d vectors from %s", len(self.mem),
                         self._file.name)
            except Exception as e:
                log.warning("score cache unreadable (%s) — recomputing", type(e).__name__)
                self.mem = {}

    @staticmethod
    def data_key(df: pd.DataFrame, cfg: Dict) -> str:
        from .config import config_hash
        payload = {"n": int(len(df)),
                   "subjects": sorted(map(str, pd.unique(df["participant"]))),
                   "cfg": config_hash(cfg)}
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def _k(self, name: str, target: str, seed: int) -> str:
        return f"{name}||{target}||{seed}"

    def has(self, name: str, target: str, seed: int) -> bool:
        return self.enabled and self._k(name, target, seed) in self.mem

    def get(self, name: str, target: str, seed: int) -> Optional[ScoreSet]:
        return self.mem.get(self._k(name, target, seed))

    def put(self, ss: ScoreSet) -> ScoreSet:
        self.mem[self._k(ss.name, ss.target, ss.seed)] = ss
        return ss

    def flush(self) -> None:
        if not self.enabled:
            return
        with open(self._file, "wb") as fh:
            pickle.dump(self.mem, fh)
        log.info("score cache: wrote %d vectors -> %s", len(self.mem), self._file.name)

    def names(self, arm: Optional[str] = None) -> List[str]:
        return sorted({s.name for s in self.mem.values() if arm is None or s.arm == arm})

    def to_csv(self, path: Path, df: pd.DataFrame) -> None:
        base = pd.DataFrame({"participant": df["participant"].to_numpy(),
                             "trial_index": df["trial_index"].to_numpy()})
        rows = []
        for s in self.mem.values():
            if len(s.scores) != len(base):
                continue
            r = base.copy()
            r["model"], r["arm"] = s.name, s.arm
            r["target"], r["seed"] = s.target, s.seed
            r["score"] = s.scores
            if s.spread is not None and len(s.spread) == len(base):
                r["spread"] = s.spread
            rows.append(r)
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(path, index=False)
