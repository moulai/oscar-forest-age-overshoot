"""Calculate return-time intervals with right censoring."""

from __future__ import annotations

from dataclasses import dataclass

from typing import Mapping, Optional, Sequence

import numpy as np

THRESHOLD_K = 1.5

DEFINED = frozenset(("returned", "right_censored"))

@dataclass(frozen=True)
class Interval:
    """An interval; infinite limits mean no finite bound, never missing data."""

    lower: float
    upper: float
    lower_strict: bool = False
    upper_strict: bool = False

    def __post_init__(self):
        if (np.isnan(self.lower) or np.isnan(self.upper)
                or self.lower > self.upper
                or self.lower == np.inf or self.upper == -np.inf):
            raise ValueError("Invalid interval bounds")

    def as_dict(self):
        return {"lower": self.lower, "upper": self.upper,
                "lower_strict": self.lower_strict,
                "upper_strict": self.upper_strict}

@dataclass(frozen=True)
class Endpoint:
    status: str
    peak_K: Optional[float] = None
    peak_year: Optional[int] = None
    return_year: Optional[Interval] = None
    duration_years: Optional[Interval] = None

    @property
    def duration_defined(self):
        return self.status in DEFINED

def _years(values):
    years = np.asarray(values)
    if (years.ndim != 1 or years.size < 2
            or not np.all(np.isfinite(years))
            or not np.array_equal(years, years.astype(np.int64))
            or not np.all(np.diff(years) == 1)):
        raise ValueError("Years must be consecutive integers")
    return years.astype(np.int64)

def trajectory_endpoints(years, temperature) -> Endpoint:
    """Extract fixed-threshold endpoints from an already rebased trajectory.

    A tied maximum uses its last year. Endpoint maxima do not identify a peak.
    For a right-censored return, r > H and D > H - p. The numeric bounds are
    H and H - p, with strictness retained separately.
    """
    years = _years(years)
    temperature = np.asarray(temperature, dtype=float)
    if temperature.shape != years.shape:
        raise ValueError("Temperature and year shapes differ")
    if not np.all(np.isfinite(temperature)):
        return Endpoint("missing")
    peak = float(np.max(temperature))
    j = int(np.flatnonzero(temperature == peak)[-1])
    peak_year = int(years[j])
    if peak <= THRESHOLD_K:
        return Endpoint("no_overshoot", peak, peak_year)
    if j == 0 or j == len(years) - 1:
        return Endpoint("unresolved_peak", peak, peak_year)

    # The first year of the final below-threshold suffix is the window return.
    if temperature[-1] <= THRESHOLD_K:
        last_above = int(np.flatnonzero(temperature[j:] > THRESHOLD_K)[-1]) + j
        returned = int(years[last_above + 1])
        r = Interval(float(returned), float(returned))
        d = Interval(float(returned - peak_year), float(returned - peak_year))
        return Endpoint("returned", peak, peak_year, r, d)
    horizon = int(years[-1])
    return Endpoint("right_censored", peak, peak_year,
                    Interval(float(horizon), np.inf, lower_strict=True),
                    Interval(float(horizon - peak_year), np.inf, lower_strict=True))

def subtract_intervals(a: Interval, b: Interval) -> Interval:
    lower, upper = a.lower - b.upper, a.upper - b.lower
    return Interval(lower, upper,
                    bool(np.isfinite(lower) and (a.lower_strict or b.upper_strict)),
                    bool(np.isfinite(upper) and (a.upper_strict or b.lower_strict)))

def median_bounds(intervals: Sequence[Interval]) -> Optional[Interval]:
    """Conservative median envelope; never discard infinite bounds.

    NumPy's median uses the mean of the middle two values for even n. Lower
    bounds here can be -inf but not +inf; upper bounds can be +inf but not
    -inf, so this operation cannot create an inf + -inf ambiguity. Strict
    endpoint bounds are conservatively closed for aggregate decisions.
    """
    if not intervals:
        return None
    return Interval(float(np.median([v.lower for v in intervals])),
                    float(np.median([v.upper for v in intervals])))
