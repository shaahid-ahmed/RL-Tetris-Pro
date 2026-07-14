"""Session rollup (Milestone 6).

Reads the append-only registry (and the frozen baselines) after a loop session
and produces:
  * a Markdown summary -- baseline vs best, the winning RewardConfig, the
    improvement with its noise band, and the honest caveats; and
  * a PNG plot of packing efficiency across variants, with the baseline and
    win-threshold reference lines, points encoded by decision status.

Pure post-hoc reporting: it never trains or evaluates, only aggregates what the
loop already recorded. Matplotlib is imported lazily so the summary works even
where plotting isn't available.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from rltetris.registry import RunRegistry


# CVD-safe status palette (Okabe-Ito) + distinct markers, so decision identity is
# never carried by color alone (dataviz: status ships with a second encoding).
_STATUS_STYLE = {
    "accept":      {"color": "#009E73", "marker": "o", "label": "accept"},
    "reject":      {"color": "#999999", "marker": "x", "label": "reject"},
    "degenerate":  {"color": "#E69F00", "marker": "s", "label": "degenerate"},
    "error":       {"color": "#D55E00", "marker": "*", "label": "error"},
}


@dataclass
class Rollup:
    baseline_name: str
    baseline_efficiency: float
    baseline_std: float
    win_threshold: float
    best_efficiency: float
    best_variant_id: Optional[str]
    best_config: Optional[Dict[str, Any]]
    improvement: float
    beat_baseline: bool
    n_variants: int
    n_accepted: int
    stop_reason: Optional[str]
    variants: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d.pop("variants", None)  # keep the summary dict compact
        return d


def build_rollup(registry_path: str, sigma: float = 2.0) -> Rollup:
    """Aggregate a session from its registry file."""
    reg = RunRegistry(registry_path)
    records = reg.read_all()

    start = next((r for r in records if r.get("record") == "session_start"), None)
    end = next((r for r in reversed(records) if r.get("record") == "session_end"), None)
    variants = [r for r in records if r.get("record") == "variant"]

    if start is not None:
        inc = start["incumbent_metrics"]
        baseline_name = start.get("incumbent_name", "incumbent")
        baseline_eff = inc["packing_efficiency"]
        baseline_std = inc.get("packing_efficiency_std", 0.0)
    else:
        baseline_name, baseline_eff, baseline_std = "unknown", 0.0, 0.0

    # Best accepted variant (falls back to baseline if nothing was accepted).
    best_eff, best_id, best_cfg = baseline_eff, None, None
    for v in variants:
        if v.get("decision") == "accept":
            m = v.get("metrics") or {}
            if m.get("packing_efficiency", float("-inf")) > best_eff:
                best_eff = m["packing_efficiency"]
                best_id = v["variant_id"]
                best_cfg = v.get("reward_config")

    # The bar a variant had to clear to count as a win over the baseline.
    win_threshold = baseline_eff + sigma * math.sqrt(2) * baseline_std

    return Rollup(
        baseline_name=baseline_name,
        baseline_efficiency=baseline_eff,
        baseline_std=baseline_std,
        win_threshold=win_threshold,
        best_efficiency=best_eff,
        best_variant_id=best_id,
        best_config=best_cfg,
        improvement=best_eff - baseline_eff,
        beat_baseline=best_eff > win_threshold,
        n_variants=len(variants),
        n_accepted=sum(1 for v in variants if v.get("decision") == "accept"),
        stop_reason=(end or {}).get("stop_reason"),
        variants=variants,
    )


def write_markdown(rollup: Rollup, out_path: str) -> str:
    """Write the human-readable session summary."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    lines: List[str] = []
    lines.append("# Autonomous Reward-Design Session Summary\n")
    lines.append(
        f"- **Baseline ({rollup.baseline_name})**: "
        f"{rollup.baseline_efficiency:.3f} ± {rollup.baseline_std:.3f} % packing efficiency"
    )
    lines.append(
        f"- **Win threshold** (baseline + {2.0}σ pooled): {rollup.win_threshold:.3f} %"
    )
    if rollup.best_variant_id:
        lines.append(
            f"- **Best accepted variant**: `{rollup.best_variant_id}` at "
            f"{rollup.best_efficiency:.3f} % "
            f"(**+{rollup.improvement:.3f}** over baseline)"
        )
    else:
        lines.append(
            "- **Best accepted variant**: none — no variant beat the baseline's noise band"
        )
    verdict = "**beat**" if rollup.beat_baseline else "did **not** beat"
    lines.append(f"- **Outcome**: the search {verdict} the manually-tuned baseline.")
    lines.append(
        f"- **Session**: {rollup.n_variants} variants tried, {rollup.n_accepted} accepted. "
        f"Stopped: {rollup.stop_reason}."
    )
    if rollup.best_config:
        lines.append("\n## Winning reward config\n")
        lines.append("```json")
        lines.append(json.dumps(rollup.best_config, indent=2))
        lines.append("```")
    lines.append("\n## Caveats\n")
    lines.append(
        "- Objective is bounding-box minimization, **not** the albano fixed-board "
        "strip-packing benchmark; these numbers are not comparable to published "
        "albano results."
    )
    lines.append("- All results are on the single albano 24-piece instance.")
    lines.append(
        "- Packing efficiency equals space utilization here because the env is "
        "collision-free by construction (overlap_gap ≈ 0)."
    )
    text = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(text)
    return out_path


def plot_session(rollup: Rollup, out_path: str) -> Optional[str]:
    """Render packing efficiency across variants. Returns the path, or None if
    matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
    except Exception:
        return None

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    # Reference lines (recessive).
    ax.axhline(rollup.baseline_efficiency, color="#444444", linestyle="--", linewidth=1.5,
               label=f"baseline ({rollup.baseline_name}) {rollup.baseline_efficiency:.2f}", zorder=1)
    ax.axhline(rollup.win_threshold, color="#444444", linestyle=":", linewidth=1.2,
               label=f"win threshold {rollup.win_threshold:.2f}", zorder=1)

    # One point per variant, x = iteration order, error bars = std, styled by
    # decision status (color + marker + legend; never color alone).
    seen_status = set()
    for i, v in enumerate(rollup.variants):
        m = v.get("metrics") or {}
        eff = m.get("packing_efficiency")
        if eff is None:
            continue
        std = m.get("packing_efficiency_std", 0.0)
        style = _STATUS_STYLE.get(v.get("decision"), _STATUS_STYLE["reject"])
        label = style["label"] if style["label"] not in seen_status else None
        seen_status.add(style["label"])
        ax.errorbar(i, eff, yerr=std, fmt=style["marker"], color=style["color"],
                    markersize=8, capsize=3, elinewidth=1, zorder=3, label=label)

    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # variant indices are integers

    ax.set_xlabel("variant (iteration order)")
    ax.set_ylabel("packing efficiency %")
    ax.set_title("Autonomous reward search — packing efficiency per variant")
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # Legend outside the plot area so it never collides with the reference lines.
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate(registry_path: str, out_dir: str = "results", sigma: float = 2.0) -> Dict[str, Any]:
    """Build the rollup and write both summary.md and rollup.png. Returns the
    summary dict plus artifact paths."""
    rollup = build_rollup(registry_path, sigma=sigma)
    md = write_markdown(rollup, os.path.join(out_dir, "summary.md"))
    png = plot_session(rollup, os.path.join(out_dir, "rollup.png"))
    out = rollup.to_dict()
    out["summary_md"] = md
    out["plot_png"] = png
    return out
