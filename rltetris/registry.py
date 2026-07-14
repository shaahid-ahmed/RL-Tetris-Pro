"""Append-only run registry (Milestone 3).

Every reward variant the loop ever tries is recorded here as one JSONL line --
including rejected and degenerate ones. Nothing is ever deleted or overwritten.
This is the audit trail (PLAN.md M4 step 6) and the anti-cherry-pick guarantee:
you can reconstruct the whole session, not just its winners.

Each record is a free-form dict; the loop writes fields like:
    variant_id, parent_id, timestamp, reward_config, hypothesis,
    metrics (the EvalResult dict), decision ("accept"/"reject"/"degenerate"),
    rationale, failure_signature, timesteps, wall_clock_s.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional


class RunRegistry:
    def __init__(self, path: str = "results/registry.jsonl"):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def append(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Append one record. A ``ts`` wall-clock timestamp is added if absent."""
        record = dict(record)
        record.setdefault("ts", time.time())
        # Append-and-flush so the file is tail-able live and crash-durable.
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return record

    def read_all(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        out: List[Dict[str, Any]] = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def accepted(self) -> List[Dict[str, Any]]:
        return [r for r in self.read_all() if r.get("decision") == "accept"]

    def best(self, metric: str = "packing_efficiency") -> Optional[Dict[str, Any]]:
        """Return the accepted record with the highest ``metrics[metric]`` mean,
        or None if nothing has been accepted yet."""
        best_rec, best_val = None, float("-inf")
        for r in self.accepted():
            m = r.get("metrics") or {}
            val = m.get(metric)
            if val is not None and val > best_val:
                best_rec, best_val = r, val
        return best_rec

    def count(self) -> int:
        return len(self.read_all())
