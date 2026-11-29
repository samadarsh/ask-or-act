"""metrics/excess.py: excess ECE and the interval that inverts its p-value. No network.

The product copy must give the study's numbers (study_analysis stays frozen at the
analysis-v1 tag), and the test it backs must not mistake an accuracy gap for a
calibration gap, which is what the ACE DA view does (Amendment 2).
"""

import numpy as np
import pytest

from ask_or_act import study_analysis as sa
from ask_or_act.metrics import ace
from ask_or_act.metrics.data import Scored
from ask_or_act.metrics.excess import excess_ece_gap, invert
from ask_or_act.metrics.report import Settings


def _scored(conf: np.ndarray, correct: np.ndarray, dataset: str = "x") -> Scored:
    n = len(conf)
    groups = tuple(f"q{i // 4}" if dataset == "mt_bench" else f"r{i}" for i in range(n))
    return Scored(
        ids=tuple(f"r{i}" for i in range(n)),
        gold=tuple("y" for _ in range(n)),
        pred=tuple("y" if c else "n" for c in correct),
        confidence=conf,
        correct=correct,
        probabilities=tuple({} for _ in range(n)),
        options=(),
        groups=groups,
        meta=tuple({} for _ in range(n)),
        dataset=dataset,
        n_errors=0,
    )


def _calibrated(rng: np.random.Generator, n: int, mean: float, levels: int = 0) -> Scored:
    conf = np.clip(rng.beta(8 * mean, 8 * (1 - mean), n), 0.01, 0.99)
    if levels:
        conf = np.round(conf * levels) / levels
        conf = np.clip(conf, 0.01, 0.99)
    return _scored(conf, rng.uniform(size=n) < conf)


@pytest.mark.parametrize("dataset", ["banking77", "mt_bench"])
def test_same_numbers_as_the_study(dataset: str) -> None:
    rng = np.random.default_rng(1)
    a = _calibrated(rng, 120, 0.8)
    b = _calibrated(rng, 120, 0.7, levels=4)
    a = _scored(a.confidence, a.correct, dataset)
    b = _scored(b.confidence, b.correct, dataset)
    settings = Settings(n_boot=200)
    study = sa.excess_test(a, b, settings)
    groups = a.groups if dataset == "mt_bench" else None
    ours = excess_ece_gap(a, b, n_boot=200, groups=groups)
    for key in ("estimate", "low", "high", "p", "n_boot", "floor_a", "floor_b"):
        assert ours[key] == pytest.approx(study[key], abs=1e-12), key


def test_invert_is_the_study_rule() -> None:
    rng = np.random.default_rng(2)
    for _ in range(50):
        d = float(rng.normal(0, 0.02))
        boot = list(rng.normal(d + rng.normal(0, 0.01), 0.02, 300))
        assert invert(d, boot, 0.95) == sa.invert(d, boot, 0.95)


def test_the_interval_excludes_zero_exactly_when_p_is_small() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        d = float(rng.normal(0, 0.02))
        r = invert(d, rng.normal(d + 0.01, 0.02, 400), 0.95)
        assert (r["low"] > 0 or r["high"] < 0) == (r["p"] <= 0.05)


def test_an_accuracy_gap_alone_is_not_a_calibration_gap() -> None:
    # Two perfectly calibrated models, 10 points apart in accuracy: DA calls the more
    # accurate one worse calibrated; the excess-ECE gap doesn't.
    rng = np.random.default_rng(4)
    a = _calibrated(rng, 20_000, 0.85)
    b = _calibrated(rng, 20_000, 0.75)
    da = ace.distribution_aligned(a.confidence, a.correct, b.confidence, b.correct, 15, "width")
    assert da.ece_gap is not None
    assert da.ece_gap > 0.05
    r = excess_ece_gap(a, b, n_boot=200)
    assert abs(r["estimate"]) < 0.01
    assert r["low"] < 0 < r["high"]


def test_a_real_calibration_gap_is_found() -> None:
    rng = np.random.default_rng(5)
    a = _calibrated(rng, 2000, 0.8)
    over = np.clip(a.confidence + 0.08, 0.01, 0.99)  # same answers, overconfident
    b = _scored(over, a.correct)
    r = excess_ece_gap(a, b, n_boot=500)
    assert r["estimate"] < -0.05
    assert r["p"] <= 0.05
    assert r["high"] < 0
