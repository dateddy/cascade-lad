"""How the three replicates on BGL test are judged (spec 2 and 4.6; D-7c42, D-1256, D-d213).

Pure functions over numbers that `cascade_eval` computed: no file, no label, no metric formula.
A share, an F1 or a cost is the mean over the replicates, compared with its threshold. Where a
rule asks for an interval above 0, the lower bound must be above 0 in every replicate (D-d213).
An undefined value (NaN) never passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

NORMAL = "normal"
COST_KEYS = ("calls", "prompt_tokens")  # H2 asks for the factor k in both


@dataclass(frozen=True)
class HypothesisThresholds:
    """The thresholds of spec 4.6, fixed on the validation period (D-7c42)."""

    delta_c: float  # smallest Spec_flag (H1)
    delta_r: float  # largest share of recall lost (H1)
    k: float  # smallest cost ratio, LLM-only to cascade (H2)
    delta_4: float  # smallest gain in J, A = 3 over A = 1 (H4)

    def __post_init__(self) -> None:
        for name in ("delta_c", "delta_r", "delta_4"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)}")
        if not self.k > 1:
            raise ValueError(f"k must be larger than 1, got {self.k}")


def _part(value: float, threshold: float, passed: bool) -> dict:
    return {"value": float(value), "threshold": float(threshold), "passed": bool(passed)}


def _verdict(parts: Mapping[str, dict]) -> dict:
    return {"passed": all(p["passed"] for p in parts.values()), "parts": dict(parts)}


def beats(diff: Mapping, margin: float = 0.0) -> dict:
    """One system beats another: mean difference above 0 and at least `margin`, and the lower
    bound of the paired interval above 0 in every replicate.

    `diff` is {"diff": mean, "seed<k>": {"diff", "ci_low", "ci_high"}, ...}.
    """
    value = diff["diff"]
    lows = {name: float(d["ci_low"]) for name, d in diff.items() if name != "diff"}
    if not lows:
        raise ValueError("a comparison needs the interval of at least one replicate")
    passed = value > 0 and value >= margin and all(low > 0 for low in lows.values())
    return {**_part(value, margin, passed), "ci_lows": lows}


def judge_h1(
    spec_flag: Sequence[float],
    rec_flag: Sequence[float],
    f1_vs_keyword: Mapping,
    t: HypothesisThresholds,
) -> dict:
    """H1, on the windows routing-only flags: clears enough, loses little, beats the keywords.

    `f1_vs_keyword` is the F1 difference over the whole split.
    """
    spec, lost = float(np.mean(spec_flag)), float(np.mean([1 - r for r in rec_flag]))
    return _verdict(
        {
            "spec_flag": _part(spec, t.delta_c, spec >= t.delta_c),
            "recall_lost": _part(lost, t.delta_r, lost <= t.delta_r),
            "f1_vs_keyword": beats(f1_vs_keyword),
        }
    )


def judge_h2(
    f1_main: Sequence[float],
    f1_llm_only: float,
    cost_main: Sequence[Mapping],
    cost_llm_only: Mapping,
    t: HypothesisThresholds,
) -> dict:
    """H2: F1 at least that of LLM-only, at least k times fewer calls and fewer input tokens.

    Each ratio is LLM-only over the mean of the replicates.
    """
    if not all(cost["tokens_complete"] for cost in cost_main):
        raise ValueError("H2 needs the tokens of every call, but a replicate has unanswered calls")
    f1 = float(np.mean(f1_main))
    parts = {"f1_vs_llm_only": _part(f1, f1_llm_only, f1 >= f1_llm_only)}
    for key in COST_KEYS:
        mean = float(np.mean([cost[key] for cost in cost_main]))
        ratio = cost_llm_only[key] / mean if mean else float("inf")
        parts[f"{key}_ratio"] = _part(ratio, t.k, ratio >= t.k)
    return _verdict(parts)


def judge_h4(j_diff: Mapping, t: HypothesisThresholds) -> dict:
    """H4: J of A = 3 minus J of A = 1, on the new-template windows."""
    return _verdict({"j_gain": beats(j_diff, t.delta_4)})


def minimum_bar(f1_diffs: Mapping[str, Mapping]) -> dict:
    """Spec 4.6: the main policy beats every baseline in F1. {baseline: F1 difference}."""
    if not f1_diffs:
        raise ValueError("the minimum bar needs at least one baseline")
    return _verdict({name: beats(diff) for name, diff in f1_diffs.items()})


def _agreement(runs: Sequence[Mapping[str, str | None]]) -> dict:
    n = len(runs[0])
    verdict = sum(len({run[g] for run in runs}) == 1 for g in runs[0])
    label = sum(len({run[g] == NORMAL for run in runs}) == 1 for g in runs[0])
    return {
        "same_verdict": {"count": verdict, "share": verdict / n},
        "same_label": {"count": label, "share": label / n},
    }


def run_agreement(verdicts: Sequence[Mapping[str, str | None]]) -> dict:
    """Agreement of the LLM runs, one {window id: verdict} each, over all runs and per pair.

    The label of a window is normal only for the verdict "normal": uncertain and a format error
    (None) are flagged.
    """
    if len(verdicts) < 2:
        raise ValueError(f"agreement needs at least two runs, got {len(verdicts)}")
    if not verdicts[0] or any(set(run) != set(verdicts[0]) for run in verdicts[1:]):
        raise ValueError("agreement needs the same, non-empty windows in every run")
    return {
        "n_windows": len(verdicts[0]),
        **_agreement(verdicts),
        "pairs": {
            f"run{i + 1}_run{j + 1}": _agreement([verdicts[i], verdicts[j]])
            for i, j in combinations(range(len(verdicts)), 2)
        },
    }
