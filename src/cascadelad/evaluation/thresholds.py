"""Label-free threshold policies (D-cbb3, spec 3.5).

A policy turns the scores of normal-only validation windows into one threshold tau. Policies see
scores and config only, never labels; a test asserts that no signature has a label argument.
A window is flagged when its score is strictly greater than tau, or at least tau when the tie
rule (D-f7a6, `compute_decision`) picks the inclusive comparison for that run.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

THRESHOLDS: dict[str, Callable[..., float]] = {}


def register_threshold(name: str) -> Callable[[Callable[..., float]], Callable[..., float]]:
    def decorator(fn: Callable[..., float]) -> Callable[..., float]:
        if name in THRESHOLDS:
            raise ValueError(f"threshold '{name}' is already registered")
        THRESHOLDS[name] = fn
        return fn

    return decorator


def check_scores(scores) -> np.ndarray:
    """Return scores as a non-empty 1-D float array of finite values, or raise ValueError."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"scores must be a non-empty 1-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("scores contain nan or inf")
    return arr


@register_threshold("val_percentile")
def val_percentile(val_scores, *, percentile: float) -> float:
    """The `percentile`-th percentile of val scores (default 99)."""
    return float(np.percentile(check_scores(val_scores), percentile))


@register_threshold("flag_rate")
def flag_rate(val_scores, *, rate: float) -> float:
    """The (1 - rate) quantile of val scores, so about `rate` of val is flagged (spec 3.5)."""
    return float(np.quantile(check_scores(val_scores), 1.0 - rate))


def compute_threshold(val_scores, cfg: Mapping) -> float:
    """Dispatch on cfg["method"]; the other cfg keys (except `fallback`) are keyword arguments."""
    method = cfg["method"]
    if method not in THRESHOLDS:
        raise KeyError(f"unknown threshold '{method}'; known: {sorted(THRESHOLDS)}")
    kwargs = {k: v for k, v in cfg.items() if k not in ("method", "fallback")}
    return THRESHOLDS[method](val_scores, **kwargs)


def target_flag_rate(cfg: Mapping) -> float:
    """The val flag rate a policy aims at: 1 - percentile/100, `rate`, or POT's `risk`."""
    method = cfg["method"]
    if method == "val_percentile":
        return 1.0 - float(cfg["percentile"]) / 100.0
    if method == "flag_rate":
        return float(cfg["rate"])
    if method == "pot":
        return float(cfg["risk"])
    raise KeyError(f"no flag-rate target for threshold '{method}'")


def choose_inclusive(val_scores, tau: float, target: float) -> bool:
    """Tie rule (D-f7a6): True iff `score >= tau` gives a val flag rate strictly nearer `target`
    than `score > tau`. An equal distance keeps the strict comparison (spec 3.5)."""
    s = check_scores(val_scores)
    strict, inclusive = float(np.mean(s > tau)), float(np.mean(s >= tau))
    return abs(inclusive - target) < abs(strict - target)


@dataclass(frozen=True)
class Decision:
    """A fitted threshold: flag when score > tau (or >= tau if `inclusive`)."""

    tau: float
    inclusive: bool
    method: str  # policy actually used; the fallback's name when the primary policy was invalid
    target: float  # val flag rate the policy aims at
    val_flag_rate: float  # val flag rate actually reached with (tau, inclusive)


def compute_decision(val_scores, cfg: Mapping) -> Decision:
    """tau from the policy on val scores, then the nearer comparison by the tie rule (D-f7a6).

    If the policy raises ValueError (e.g. POT with too few excesses) and cfg has a `fallback`
    policy cfg, the fallback is used instead and `method` names it. Reads scores and config only.
    """
    s = check_scores(val_scores)
    policy = {k: v for k, v in cfg.items() if k != "fallback"}
    try:
        tau = compute_threshold(s, policy)
    except ValueError:
        if cfg.get("fallback") is None:
            raise
        policy = dict(cfg["fallback"])
        tau = compute_threshold(s, policy)
    target = target_flag_rate(policy)
    inclusive = choose_inclusive(s, tau, target)
    return Decision(
        tau=tau,
        inclusive=inclusive,
        method=policy["method"],
        target=target,
        val_flag_rate=float(apply_threshold(s, tau, inclusive=inclusive).mean()),
    )


def apply_threshold(scores, tau: float, inclusive: bool = False) -> np.ndarray:
    """1 where score > tau (score >= tau if `inclusive`), else 0 (int8)."""
    s = check_scores(scores)
    return ((s >= tau) if inclusive else (s > tau)).astype(np.int8)
