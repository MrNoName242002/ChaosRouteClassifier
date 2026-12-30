"""Statistical and dynamical metrics for 1D time-series analysis."""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import kurtosis as _scipy_kurtosis


def kurtosis(trajectory: np.ndarray) -> float:
    """Compute the Fisher kurtosis of a trajectory."""
    return float(_scipy_kurtosis(trajectory))


def attractor_range(trajectory: np.ndarray) -> float:
    """Compute the peak-to-peak range (diameter) of a trajectory."""
    return float(np.ptp(trajectory))


def standard_deviation(trajectory: np.ndarray) -> float:
    """Compute the standard deviation of a trajectory."""
    return float(np.std(trajectory))


def mean_absolute_deviation(trajectory: np.ndarray) -> float:
    """Compute the mean absolute deviation from the trajectory mean."""
    mean_val = np.mean(trajectory)
    return float(np.mean(np.abs(trajectory - mean_val)))


def shannon_entropy(trajectory: np.ndarray, bins: int = 50) -> float:
    """Estimate Shannon entropy (in nats) via histogram binning."""
    counts, _ = np.histogram(trajectory, bins=bins)
    counts_nonzero = counts[counts > 0]
    probabilities = counts_nonzero / len(trajectory)
    return float(-np.sum(probabilities * np.log(probabilities)))


def permutation_entropy(trajectory: np.ndarray, order: int) -> float:
    """Compute normalized permutation entropy of embedding dimension ``order``."""
    n_points = len(trajectory)
    if order < 2 or order > n_points:
        raise ValueError(f"order must be between 2 and len(trajectory) ({n_points}).")

    n_factorial = math.factorial(order)
    windows = sliding_window_view(trajectory, window_shape=order)
    ranks = np.argsort(windows, axis=1)
    _, counts = np.unique(ranks, axis=0, return_counts=True)
    probabilities = counts / (n_points - order + 1)

    h_n = -np.sum(probabilities * np.log2(probabilities))
    h_max = np.log2(n_factorial)
    return float(h_n / h_max)


def space_coverage(
    data: np.ndarray,
    num_bins: Optional[int] = None,
    global_min: Optional[float] = None,
    global_max: Optional[float] = None,
) -> Union[float, np.ndarray]:
    """Compute the fraction of phase-space bins visited by a trajectory.

    Supports both 1D arrays (single trajectory) and 2D arrays (batch of trajectories).
    """
    num_bins = int(np.sqrt(data.shape[-1])) if num_bins is None else num_bins
    ts_min = float(data.min()) if global_min is None else global_min
    ts_max = float(data.max()) if global_max is None else global_max

    if ts_min == ts_max:
        return 1.0 / num_bins if data.ndim == 1 else np.ones(data.shape[0]) / num_bins

    bin_indices = ((data - ts_min) / (ts_max - ts_min) * (num_bins - 1)).astype(np.int32)
    bins_2d = np.atleast_2d(bin_indices)

    sorted_bins = np.sort(bins_2d, axis=1)
    occupied_bins = (sorted_bins[:, 1:] != sorted_bins[:, :-1]).sum(axis=1) + 1
    coverage = occupied_bins / num_bins

    return float(coverage[0]) if data.ndim == 1 else coverage


def normalized_difference_index(a: float, b: float) -> float:
    """Compute the normalized difference index ``(a - b) / (a + b)``."""
    denom = a + b
    if denom == 0:
        return 0.0
    return float((a - b) / denom)


def normalized_space_coverage_difference(
    first_trajectory: np.ndarray,
    second_trajectory: np.ndarray,
) -> float:
    """Compute the normalized difference in phase-space coverage between two trajectories."""
    first_cov = float(space_coverage(first_trajectory))
    second_cov = float(space_coverage(second_trajectory))
    return normalized_difference_index(first_cov, second_cov)


def _get_run_length(mask: np.ndarray) -> np.ndarray:
    """Return lengths of consecutive ``True`` runs in a 1D boolean mask."""
    padded = np.pad(mask, (1, 1), mode="constant", constant_values=False)
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    if len(starts) == 0:
        return np.array([], dtype=int)

    return ends - starts


def get_average_laminar_length_p_step(time_series: np.ndarray, period: int) -> float:
    """Measure the mean length of laminar phases relative to a reference period ``period``.

    A time step is considered laminar if ``|x[t + p] - x[t]|`` stays below
    10% of ``min(std(x), ptp(x))``.
    """
    if period <= 0 or period >= len(time_series):
        return 0.0

    diffs = np.abs(time_series[period:] - time_series[:-period])

    diameter_max = float(np.ptp(time_series))
    diameter_mean = float(np.std(time_series))
    threshold = 0.10 * min(diameter_mean, diameter_max)

    is_laminar_mask = diffs < threshold
    if np.all(is_laminar_mask):
        return float(len(time_series))

    run_lengths = _get_run_length(is_laminar_mask)
    if len(run_lengths) == 0:
        return 0.0

    return float(np.mean(run_lengths + period))
