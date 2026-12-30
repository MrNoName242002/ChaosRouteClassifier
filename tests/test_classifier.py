"""Unit and integration tests for chaos_route_classifier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chaos_route_classifier import (
    BifurcationDiagram,
    ChaosRouteClassifier,
    ChaosZeroOneTest,
    ClassifierConfig,
    ConcatenateSweeps,
    DynamicsState,
    LinearPathSweep,
    RegularDynamics,
    SimulationPipeline,
    SweepKFixedOmega,
    SweepKFixedW,
    SweepKIrrationalW,
    SweepOmegaFixedK,
    attractor_range,
    get_average_laminar_length_p_step,
    kurtosis,
    mean_absolute_deviation,
    normalized_difference_index,
    permutation_entropy,
    plot_classified_transitions,
    shannon_entropy,
    space_coverage,
    standard_deviation,
)


class TestMetrics(unittest.TestCase):
    def test_basic_statistics_and_kurtosis_no_recursion(self) -> None:
        rng = np.random.default_rng(0)
        data = rng.normal(0.0, 1.0, size=2000)
        k_val = kurtosis(data)
        self.assertTrue(np.isfinite(k_val))
        self.assertAlmostEqual(k_val, 0.0, delta=0.3)
        self.assertGreater(attractor_range(data), 0.0)
        self.assertAlmostEqual(standard_deviation(data), 1.0, delta=0.1)
        self.assertGreater(mean_absolute_deviation(data), 0.5)
        self.assertGreater(shannon_entropy(data), 2.0)

    def test_permutation_entropy_bounds(self) -> None:
        monotone = np.linspace(0.0, 1.0, 200)
        self.assertAlmostEqual(permutation_entropy(monotone, order=3), 0.0, places=6)

        rng = np.random.default_rng(1)
        noise = rng.random(2000)
        self.assertGreater(permutation_entropy(noise, order=3), 0.95)

    def test_space_coverage_1d_and_2d(self) -> None:
        const = np.ones(100) * 0.5
        self.assertAlmostEqual(space_coverage(const, num_bins=10), 0.1)

        uniform = np.linspace(0.0, 1.0, 1000)
        self.assertAlmostEqual(space_coverage(uniform, num_bins=50), 1.0)

        batch = np.vstack([uniform, np.linspace(0.0, 1.0, 1000)])
        covs = space_coverage(batch, num_bins=50)
        self.assertEqual(covs.shape, (2,))
        np.testing.assert_allclose(covs, [1.0, 1.0])

    def test_normalized_difference_index_zero_safe(self) -> None:
        self.assertEqual(normalized_difference_index(0.0, 0.0), 0.0)
        self.assertAlmostEqual(normalized_difference_index(3.0, 1.0), 0.5)

    def test_laminar_length_periodic_and_non_laminar(self) -> None:
        # Pure period-3 signal should be 100% laminar
        periodic = np.tile([0.1, 0.5, 0.9], 200)
        self.assertEqual(get_average_laminar_length_p_step(periodic, period=3), len(periodic))

        # Edge case: period >= length returns 0.0
        self.assertEqual(get_average_laminar_length_p_step(periodic[:3], period=3), 0.0)


class TestDetectors(unittest.TestCase):
    def test_regular_dynamics_constant_and_periodic(self) -> None:
        rd = RegularDynamics()

        # Constant trajectory (fixed point -> period 1)
        const_freqs = rd.analyze(np.ones(500))
        period, conf = rd.classify(const_freqs, n_samples=500)
        self.assertEqual(period, 1)
        self.assertEqual(conf, 1.0)

        # Period-2 signal (Nyquist frequency check)
        p2 = np.cos(2.0 * np.pi * np.tile([0.2, 0.7], 1000))
        p2_freqs = rd.analyze(p2)
        period, _ = rd.classify(p2_freqs, n_samples=len(p2))
        self.assertEqual(period, 2)

    def test_regular_dynamics_quasiperiodic_circle_map(self) -> None:
        golden = (np.sqrt(5.0) - 1.0) / 2.0
        pipe = SimulationPipeline(
            SweepKFixedOmega(omega_fixed=golden, k_start=0.5, k_end=0.5, k_points=1),
            datapoints_per_parameter=2000,
            transient_iterations=2000,
            use_continuation=False,
        )
        traj, _, _ = next(pipe.next_trajectory(x0=0.12345))
        rd = RegularDynamics()
        freqs = rd.analyze(np.cos(2.0 * np.pi * traj))
        period, _ = rd.classify(freqs, n_samples=len(traj))
        self.assertEqual(period, 0)

    def test_zero_one_test_regular_vs_chaos(self) -> None:
        rng = np.random.default_rng(42)

        # Periodic orbit (K = 1.0, Omega = 0.5 -> period 2)
        p_reg = SimulationPipeline(
            SweepKFixedOmega(omega_fixed=0.5, k_start=1.0, k_end=1.0, k_points=1),
            datapoints_per_parameter=1000,
            transient_iterations=2000,
            use_continuation=False,
        )
        traj_reg, _, _ = next(p_reg.next_trajectory(x0=0.12345))
        k_reg = ChaosZeroOneTest(np.cos(2.0 * np.pi * traj_reg)).test_random_c(30, rng=rng)
        self.assertLess(k_reg, 0.2)

        # Strongly chaotic orbit (K = 5.0, Omega = 0.5)
        p_ch = SimulationPipeline(
            SweepKFixedOmega(omega_fixed=0.5, k_start=5.0, k_end=5.0, k_points=1),
            datapoints_per_parameter=1000,
            transient_iterations=2000,
            use_continuation=False,
        )
        traj_ch, _, _ = next(p_ch.next_trajectory(x0=0.12345))
        k_ch = ChaosZeroOneTest(np.cos(2.0 * np.pi * traj_ch)).test_random_c(30, rng=rng)
        self.assertGreater(k_ch, 0.7)


class TestPipeline(unittest.TestCase):
    def test_concatenate_sweeps_step_count_matches_yielded(self) -> None:
        s1 = SweepKFixedOmega(omega_fixed=0.5, k_start=0.0, k_end=1.0, k_points=5)
        s2 = SweepKFixedOmega(omega_fixed=0.5, k_start=1.0, k_end=2.0, k_points=5)
        combined = ConcatenateSweeps([s1, s2])
        self.assertEqual(combined.get_steps(), 9)

        yielded = []
        while True:
            has_next, omega, k = combined.get_next()
            if not has_next:
                break
            yielded.append((omega, k))
        self.assertEqual(len(yielded), combined.get_steps())

    def test_linear_and_winding_strategies(self) -> None:
        lin = LinearPathSweep(0.1, 0.5, 0.5, 1.5, num_steps=4)
        self.assertEqual(lin.get_steps(), 4)
        ok, omega, k = lin.get_next()
        self.assertTrue(ok)
        self.assertAlmostEqual(omega, 0.1)
        self.assertAlmostEqual(k, 0.5)

        fixed_w = SweepKFixedW(k_start=0.0, k_end=0.5, p=1, q=2, k_points=3)
        ok, omega, k = fixed_w.get_next()
        self.assertTrue(ok)
        self.assertAlmostEqual(omega, 0.5, places=6)

        golden = (np.sqrt(5.0) - 1.0) / 2.0
        irr = SweepKIrrationalW(k_start=0.0, k_end=0.5, R=golden, depth=6, k_points=2)
        self.assertEqual((irr.p, irr.q), (8, 13))

    def test_pipeline_yields_independent_copies(self) -> None:
        pipe = SimulationPipeline(
            SweepOmegaFixedK(k_fixed=1.0, omega_start=0.2, omega_end=0.4, omega_points=2),
            datapoints_per_parameter=50,
            transient_iterations=100,
            continuation_settling_time=50,
            use_continuation=True,
        )
        trajs = [t for t, _, _ in pipe.next_trajectory(x0=0.12345)]
        self.assertEqual(len(trajs), 2)
        self.assertFalse(np.shares_memory(trajs[0], trajs[1]))


class TestClassifierAndPlotting(unittest.TestCase):
    def test_period_doubling_and_chaos_transitions(self) -> None:
        np.random.seed(42)
        strategy = SweepKFixedOmega(omega_fixed=0.5, k_start=1.35, k_end=2.1, k_points=45)
        pipe = SimulationPipeline(
            strategy=strategy,
            datapoints_per_parameter=2000,
            transient_iterations=2000,
            continuation_settling_time=300,
            use_continuation=True,
        )
        config = ClassifierConfig(
            n_samples=2000, max_period=64, zero_one_n_c=20, chaos_k_threshold=0.2
        )
        classifier = ChaosRouteClassifier(config)
        diagram = BifurcationDiagram()

        last_k = 1.95
        for traj, _, k in pipe.next_trajectory(x0=0.12345):
            classifier.step(traj, para=k)
            diagram.add_trajectory(traj[:200], k)
            last_k = k

        transitions = classifier.get_transitions(final_para=last_k)
        states = [s for s, _, _ in transitions]

        self.assertEqual(states[-1], DynamicsState.END)
        self.assertIn(DynamicsState.PERIODIC, states)
        self.assertIn(DynamicsState.CASCADE, states)
        self.assertIn(DynamicsState.CHAOS, states)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "bifurcation.png"
            plot_classified_transitions(diagram, transitions, verbose=False)
            saved = diagram.save(out_path, dpi=80, xlabel=r"$K$")
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 1000)
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
