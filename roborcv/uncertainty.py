"""Distributions, Monte Carlo summaries and accuracy-first multi-camera fusion.

Every measured number in roborcv is carried as Monte Carlo samples and summarised with
percentiles. Fusion of independent measurements (for example, one per camera) uses
inverse-covariance weighting, and inflates the result by the Birge ratio when the
measurements disagree by more than their stated errors. Agreement can shrink an
interval; disagreement always widens it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import stats

from . import config

PCTS = (2.5, 5.0, 50.0, 95.0, 97.5)


def sample(spec: dict[str, Any] | float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n samples from a small YAML-style distribution spec."""
    if isinstance(spec, (int, float)):
        return np.full(n, float(spec))
    kind = spec["dist"]
    if kind == "fixed":
        return np.full(n, float(spec["value"]))
    if kind == "uniform":
        return rng.uniform(spec["low"], spec["high"], n)
    if kind == "normal":
        return rng.normal(spec["mean"], spec["sd"], n)
    if kind == "truncnorm":
        a = (spec["low"] - spec["mean"]) / spec["sd"]
        b = (spec["high"] - spec["mean"]) / spec["sd"]
        return stats.truncnorm.rvs(a, b, loc=spec["mean"], scale=spec["sd"], size=n, random_state=rng)
    if kind == "lognormal":
        return rng.lognormal(np.log(spec["median"]), spec["sigma"], n)
    raise ValueError(f"unknown distribution {kind!r}")


def mass_samples(weight_class: int, n: int, rng: np.random.Generator,
                 spec: config.RobotSpec | None = None) -> np.ndarray:
    """Robot mass draws in kg. A known mass in robots.yaml overrides the class prior."""
    if spec is not None and spec.mass_kg is not None:
        sd = spec.mass_sd_kg if spec.mass_sd_kg is not None else 0.005 * spec.mass_kg
        return rng.normal(spec.mass_kg, sd, n)
    lg = config.league()
    limit = config.class_limit_kg(weight_class)
    if spec is not None and spec.bonus:
        wc = lg["weight_classes"][int(weight_class)]
        limit += wc["walker_bonus_kg"] if spec.bonus == "walker" else wc["ntl_bonus_kg"]
    frac = sample(lg["priors"]["mass_fraction_of_limit"], n, rng)
    return limit * frac


@dataclass
class Quantity:
    """A measured quantity: Monte Carlo samples plus percentile summary."""
    name: str
    unit: str
    samples: np.ndarray
    notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.samples = np.asarray(self.samples, dtype=np.float64).ravel()

    @property
    def finite(self) -> np.ndarray:
        """The samples that are numbers."""
        s = self.samples
        return s[np.isfinite(s)]

    def pct(self, q: float) -> float:
        """The q-th percentile (q from 0 to 100), NaN with no usable sample."""
        f = self.finite
        return float(np.percentile(f, q)) if f.size else float("nan")

    @property
    def median(self) -> float:
        """Middle of the samples."""
        return self.pct(50)

    @property
    def mean(self) -> float:
        """Average of the samples."""
        f = self.finite
        return float(f.mean()) if f.size else float("nan")

    @property
    def sd(self) -> float:
        """Standard deviation of the samples."""
        f = self.finite
        return float(f.std(ddof=1)) if f.size > 1 else float("nan")

    def summary(self) -> dict[str, float]:
        """Percentiles (p5, p50, p95, ...), mean, sd, and how many samples were usable (n) or not
        (n_bad)."""
        f = self.finite
        out = {f"p{q:g}".replace(".", "_"): (float(np.percentile(f, q)) if f.size else float("nan")) for q in PCTS}
        out.update(mean=self.mean, sd=self.sd, n=int(f.size), n_bad=int(self.samples.size - f.size))
        return out


@dataclass
class FusionResult:
    mean: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    birge: float          # sqrt(chi2/dof); > 1 means views disagree more than their errors allow
    inflated: bool
    weights: np.ndarray   # relative weight of each input (trace-based, for reporting)


def fuse(means: Sequence[np.ndarray], covs: Sequence[np.ndarray], inflate: bool = True) -> FusionResult:
    """Inverse-covariance fusion of independent vector estimates with Birge-ratio inflation."""
    mus = [np.atleast_1d(np.asarray(m, dtype=float)) for m in means]
    cvs = [np.atleast_2d(np.asarray(c, dtype=float)) for c in covs]
    if not mus:
        raise ValueError("nothing to fuse")
    d = mus[0].size
    if len(mus) == 1:
        return FusionResult(mus[0], cvs[0], 0.0, 0, float("nan"), False, np.ones(1))
    ws = []
    for c in cvs:
        c = c + np.eye(d) * 1e-18
        ws.append(np.linalg.inv(c))
    w_sum = np.sum(ws, axis=0)
    cov = np.linalg.inv(w_sum)
    mean = cov @ np.sum([w @ m for w, m in zip(ws, mus)], axis=0)
    chi2 = float(sum((m - mean) @ w @ (m - mean) for w, m in zip(ws, mus)))
    dof = d * (len(mus) - 1)
    birge = float(np.sqrt(chi2 / dof)) if dof > 0 else float("nan")
    inflated = bool(inflate and dof > 0 and birge > 1.0)
    if inflated:
        cov = cov * birge ** 2
    tr = np.array([np.trace(w) for w in ws])
    return FusionResult(mean, cov, chi2, dof, birge, inflated, tr / tr.sum())


def beta_interval(k: int, n: int, level: float = 0.90) -> tuple[float, float, float]:
    """Jeffreys interval for a rate k/n (used for failure rates across fights)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    a, b = k + 0.5, n - k + 0.5
    lo = 0.0 if k == 0 else float(stats.beta.ppf((1 - level) / 2, a, b))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - (1 - level) / 2, a, b))
    return k / n, lo, hi


def coverage(truth: Iterable[float], lows: Iterable[float], highs: Iterable[float]) -> float:
    """Share of true values inside their intervals. A 90% interval should give about 0.9."""
    t, lo, hi = (np.asarray(list(x), dtype=float) for x in (truth, lows, highs))
    ok = np.isfinite(t) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((t[ok] >= lo[ok]) & (t[ok] <= hi[ok]))) if ok.any() else float("nan")
