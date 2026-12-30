"""Detectors for regular (periodic / quasiperiodic) and chaotic dynamics."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import scipy.signal as signal
from scipy.signal import find_peaks


class ChaosZeroOneTest:
    """Gottwald–Melbourne 0-1 test for distinguishing regular from chaotic dynamics.

    Returns an asymptotic growth rate ``K`` close to ``0`` for regular dynamics
    (periodic or quasiperiodic) and close to ``1`` for chaotic dynamics.
    """

    def __init__(self, trajectory: np.ndarray):
        self.trajectory = np.asarray(trajectory, dtype=float)
        self.n_points = len(self.trajectory)
        self.n_cut = self.n_points // 10

        if self.n_cut < 2:
            raise ValueError("Time series is too short for the 0-1 test (need at least 20 samples).")

        self.mean_phi = float(np.mean(self.trajectory))
        self.j = np.arange(1, self.n_points + 1)
        self.xi = np.arange(1, self.n_cut + 1)

    def get_translation_variables(self, c: float) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the 2D translation variables ``(p_c, q_c)`` for frequency ``c``."""
        p_c = np.cumsum(self.trajectory * np.cos(self.j * c))
        q_c = np.cumsum(self.trajectory * np.sin(self.j * c))
        return p_c, q_c

    def calc_single_c(self, c: float, p_c: np.ndarray, q_c: np.ndarray) -> float:
        """Compute the correlation statistic ``K_c`` for a single frequency ``c``."""
        d_c = np.zeros(self.n_cut)

        for n in range(1, self.n_cut + 1):
            diff_p = p_c[n:] - p_c[:-n]
            diff_q = q_c[n:] - q_c[:-n]

            m_c_n = np.mean(diff_p**2 + diff_q**2)
            v_osc = (self.mean_phi**2) * (1.0 - np.cos(n * c)) / (1.0 - np.cos(c))
            d_c[n - 1] = m_c_n - v_osc

        if np.std(d_c) == 0.0:
            return 0.0

        correlation_matrix = np.corrcoef(self.xi, d_c)
        return float(correlation_matrix[0, 1])

    def test_random_c(
        self,
        n_c: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """Average ``K_c`` over ``n_c`` random frequencies ``c`` in ``[pi/5, 4*pi/5]``."""
        if rng is not None:
            c_values = rng.uniform(np.pi / 5.0, 4.0 * np.pi / 5.0, n_c)
        else:
            c_values = np.random.uniform(np.pi / 5.0, 4.0 * np.pi / 5.0, n_c)

        k_results = [
            self.calc_single_c(float(c), *self.get_translation_variables(float(c)))
            for c in c_values
        ]
        return float(np.mean(k_results))


class RegularDynamics:
    """Frequency-domain analyzer for periodic and quasiperiodic time series.

    Uses a Blackman–Harris windowed FFT to extract dominant spectral peaks and
    checks whether they form harmonics of a single fundamental frequency (periodic)
    or integer linear combinations of two incommensurate frequencies (quasiperiodic).
    """

    def __init__(self, window_limit_db: float = -70.0):
        self.window_limit = window_limit_db
        self.amplitude: np.ndarray = np.array([])
        self.freqs: np.ndarray = np.array([])
        self.amplitude_db: np.ndarray = np.array([])

    def analyze(self, trajectory: np.ndarray) -> np.ndarray:
        """Compute FFT magnitude spectrum and return peak frequencies sorted by power."""
        n = len(trajectory)
        data = trajectory - np.mean(trajectory)

        window = signal.windows.blackmanharris(n)
        windowed_data = data * window

        fft_complex = np.fft.rfft(windowed_data)
        self.amplitude = ((2.0 / np.sum(window)) * np.abs(fft_complex))[1:]
        self.freqs = np.fft.rfftfreq(n)[1:]

        max_amplitude = float(np.max(self.amplitude)) if len(self.amplitude) > 0 else 0.0
        if max_amplitude <= 1e-15:
            self.amplitude_db = np.full_like(self.amplitude, -300.0)
            return np.array([], dtype=float)

        ratio = np.maximum(self.amplitude / max_amplitude, 1e-15)
        self.amplitude_db = 20.0 * np.log10(ratio)

        peaks_indices, _ = find_peaks(self.amplitude_db, height=self.window_limit)

        # Boundary check for Nyquist peak (period-2 dynamics)
        if (
            len(self.amplitude_db) > 1
            and self.amplitude_db[-1] > self.amplitude_db[-2]
            and self.amplitude_db[-1] > self.window_limit
        ):
            peaks_indices = np.append(peaks_indices, len(self.amplitude_db) - 1)

        peak_freqs = self.freqs[peaks_indices]
        peak_amplitudes = self.amplitude_db[peaks_indices]

        sorted_indices = np.argsort(peak_amplitudes)[::-1]
        return peak_freqs[sorted_indices]

    def check_quasiperiodicity(
        self,
        sorted_freqs: np.ndarray,
        eps: float,
        k_max: int,
    ) -> Tuple[bool, float]:
        """Check whether all peaks are integer linear combinations of two base frequencies."""
        if len(sorted_freqs) < 2:
            return False, 0.0

        f1 = sorted_freqs[0]
        f2 = None

        # Find f2: strongest peak that is not a harmonic of f1
        for f in sorted_freqs[1:]:
            k = round(f / f1) if f1 > 0 else 0
            if abs(f - k * f1) > eps:
                f2 = f
                break

        if f2 is None:
            return False, 0.0

        errors = []
        for f in sorted_freqs:
            best_error = float("inf")

            for m in range(-k_max, k_max + 1):
                for n in range(-k_max, k_max + 1):
                    # Fold combination frequency back into the Nyquist interval [0, 0.5]
                    c = abs(m * f1 + n * f2) % 1.0
                    comb_freq = min(c, 1.0 - c)

                    error = abs(f - comb_freq)
                    if error < best_error:
                        best_error = error

            if best_error > eps:
                return False, 0.0

            errors.append(best_error)

        mean_error = float(np.mean(errors))
        confidence = max(0.0, 1.0 - (mean_error / eps))
        return True, float(confidence)

    def check_periodicity(
        self,
        sorted_freqs: np.ndarray,
        max_period: int,
        eps: float,
    ) -> Tuple[int, float]:
        """Check whether all peaks are harmonics of a fundamental frequency ``1 / p``."""
        for p in range(1, max_period + 1):
            is_harmonic = True
            errors = []

            for f in sorted_freqs:
                k = round(f * p)
                # Ignore peaks below fundamental frequency 1/p (e.g. DC leakage)
                if k == 0:
                    continue

                nearest_harmonic_freq = k * (1.0 / p)
                error = abs(f - nearest_harmonic_freq)

                if error > eps:
                    is_harmonic = False
                    break
                errors.append(error)

            if is_harmonic and len(errors) > 0:
                mean_error = float(np.mean(errors))
                confidence = max(0.0, 1.0 - (mean_error / eps))
                return p, float(confidence)

        return -1, 0.0

    def classify(
        self,
        sorted_freqs: np.ndarray,
        n_samples: int,
        max_period: int = 256,
    ) -> Tuple[int, float]:
        """Classify extracted spectral peaks.

        Returns ``(period, confidence)`` where:
        - ``period > 0`` indicates periodic dynamics of that period,
        - ``period == 0`` indicates quasiperiodic dynamics,
        - ``period == -1`` indicates neither (broadband / potentially chaotic).
        """
        if len(sorted_freqs) == 0:
            return 1, 1.0

        df = 1.0 / n_samples
        eps = 3.0 * df
        k_max = int(np.sqrt(1.0 / (8.0 * eps)))

        # Guard against harmonic grids denser than the frequency tolerance 2*eps
        effective_max_period = min(max_period, max(1, n_samples // 10))

        period, periodic_confidence = self.check_periodicity(
            sorted_freqs, effective_max_period, eps
        )
        is_quasiperiodic, quasiperiodic_confidence = self.check_quasiperiodicity(
            sorted_freqs, eps, k_max
        )

        if periodic_confidence >= quasiperiodic_confidence and period > 0:
            return period, periodic_confidence
        if is_quasiperiodic:
            return 0, quasiperiodic_confidence

        return -1, 0.0
