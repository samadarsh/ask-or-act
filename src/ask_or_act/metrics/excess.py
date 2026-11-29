"""Excess ECE and the paired test of its gap, used by ``compare`` and ``gate``.

**Why not the ACE DA view.** DA reweights examples by correctness and leaves the
confidences alone (arXiv 2606.30814 v2 §4.2), so when two models' accuracies differ a
perfectly calibrated model looks miscalibrated: DA penalises the more accurate one, and
IA favours it by about as much. With 200,000 examples per model, two perfectly
calibrated models at 85% and 75% accuracy have a raw ECE gap of −0.002 and a DA gap of
+0.091 (docs/analysis-plan.md, Amendment 2). DA and IA are therefore diagnostics here,
never a verdict.

**Why not raw ECE.** It is biased upward on finite samples, by an amount that depends on
n and on how many distinct confidence values a model uses. A model with 4 confidence
values and one with 100 differ in raw ECE even when both are perfectly calibrated.

**Excess ECE** is a model's raw top-label ECE (equal-width bins) minus its own noise
floor: the mean ECE of a perfectly calibrated model with the same n and the same
confidences (``calibration.ece_noise_floor``, 500 seeded simulations). The paired gap

    (ECE_A − floor_A) − (ECE_B − floor_B)

is tested with the centered paired bootstrap. The floors are a fixed adjustment: they
move the estimate, not the resampled spread. This is the study's Q1 measure (Amendment
2). It is not a guarantee, so there is no theorem to cite; its null behaviour was
checked by simulation (Amendment 2's table, ``scripts/excess_ece_null.py``, and
docs/gate-simulation.md for the gate).

``invert`` and ``excess_ece_gap`` are copies of ``invert`` and ``excess_test`` in the
study's analysis module, which stays with the study (not in the wheel, frozen at the
analysis-v1 tag). tests/test_metrics_excess.py checks that the copies give the same
numbers.
"""

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from ask_or_act.metrics.calibration import ece_fast, ece_noise_floor
from ask_or_act.metrics.data import IntArray, Scored
from ask_or_act.metrics.stats import iter_resamples

_TOL = 1e-12  # the same tie tolerance as metrics.stats._paired

CAVEAT = (
    "diagnostic only: when accuracies differ, DA penalises the more accurate model and "
    "IA favours it, even if both are perfectly calibrated"
)


def invert(d: float | None, boot: Iterable[float | None], level: float) -> dict[str, Any]:
    """The centered bootstrap p-value of "gap = 0" and the interval that inverts it.

    With e_b = |d*_b − d| over the B resamples where the gap is defined:

    - p = (1 + #{e_b ≥ |d|}) / (B + 1), as metrics.stats.paired_bootstrap;
    - the interval is d ± h: every θ whose test of "gap = θ" has p > 1 − level. That
      holds when #{e_b ≥ |d − θ|} > m, with m = ⌊(1 − level)(B + 1)⌋ − 1, so h is the
      (m + 1)-th largest e_b (plus the tie tolerance).

    So the interval excludes 0 exactly when p ≤ 1 − level, and it is symmetric because
    the p-value is. (A percentile or basic interval can disagree with this p-value for
    ECE: a resample's ECE carries its own upward bias, so the resampled gaps aren't
    centred on the observed one.) ``level`` is the confidence level, e.g. 0.95."""
    vals = np.array([x for x in boot if x is not None], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if d is None or not np.isfinite(d) or len(vals) == 0:
        return {"estimate": d, "low": None, "high": None, "p": None, "n_boot": len(vals)}
    e = np.sort(np.abs(vals - d))
    big = len(e)
    m = int(np.floor((1 - level) * (big + 1) + 1e-9)) - 1
    h = float("inf") if m < 0 or m >= big else float(e[big - m - 1]) + _TOL
    extreme = int(np.sum(e >= abs(d) - _TOL))
    return {
        "estimate": float(d),
        "low": float(d - h),
        "high": float(d + h),
        "p": min(1.0, (1 + extreme) / (big + 1)),
        "n_boot": big,
        "interval": "inverts the centered p",
    }


def floor_mean(confidence: np.ndarray, *, n_bins: int, seed: int = 0) -> float:
    """The ECE noise-floor mean (equal-width bins): what a perfectly calibrated model with
    these confidences would score at this n, on average."""
    return ece_noise_floor(confidence, n_bins=n_bins, strategy="width", seed=seed).mean


def excess_ece_gap(
    a: Scored,
    b: Scored,
    *,
    n_bins: int = 15,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The paired gap in excess ECE, A − B (negative: A better calibrated), with its
    two-sided centered p-value and the interval of ``invert``. ``a`` and ``b`` must be
    aligned on the same ids (metrics.data.align). Also returns each side's raw ECE,
    floor and excess ECE, and the resampled gaps (``draws``) for one-sided use."""
    fa = floor_mean(a.confidence, n_bins=n_bins, seed=seed)
    fb = floor_mean(b.confidence, n_bins=n_bins, seed=seed)
    shift = fa - fb

    def gap(idx: IntArray) -> float:
        ea = ece_fast(a.confidence[idx], a.correct[idx], n_bins=n_bins, strategy="width")
        eb = ece_fast(b.confidence[idx], b.correct[idx], n_bins=n_bins, strategy="width")
        return float(ea - eb - shift)

    full = np.arange(len(a), dtype=np.intp)
    ece_a = ece_fast(a.confidence, a.correct, n_bins=n_bins, strategy="width")
    ece_b = ece_fast(b.confidence, b.correct, n_bins=n_bins, strategy="width")
    d = gap(full)
    draws = [gap(i) for i in iter_resamples(len(a), n_boot=n_boot, seed=seed, groups=groups)]
    return {
        **invert(d, draws, level),
        "ece_a": float(ece_a),
        "ece_b": float(ece_b),
        "floor_a": fa,
        "floor_b": fb,
        "excess_a": float(ece_a - fa),
        "excess_b": float(ece_b - fb),
        "draws": draws,
    }
