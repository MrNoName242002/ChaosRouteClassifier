"""Run an end-to-end parameter sweep, classify routes to chaos, and plot the bifurcation diagram."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

# Allow running directly without prior `pip install -e .`
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chaos_route_classifier import (
    BifurcationDiagram,
    ChaosRouteClassifier,
    ClassifierConfig,
    ParameterStrategy,
    SimulationPipeline,
    STATE_LABELS_DE,
    STATE_LABELS_EN,
    SweepKFixedOmega,
    SweepKFixedW,
    SweepKIrrationalW,
    SweepOmegaFixedK,
    plot_classified_transitions,
)

GOLDEN_MEAN = (np.sqrt(5.0) - 1.0) / 2.0


def build_preset(name: str, steps: int) -> Tuple[ParameterStrategy, str, str]:
    """Return ``(strategy, sweep_var, xlabel)`` for a named parameter-sweep preset."""
    if name == "omega-sweep":
        return (
            SweepOmegaFixedK(k_fixed=4.6, omega_start=0.0, omega_end=1.0, omega_points=steps),
            "omega",
            r"$\Omega$",
        )
    if name == "period-doubling":
        return (
            SweepKFixedOmega(omega_fixed=0.5, k_start=1.85, k_end=1.95, k_points=steps),
            "k",
            r"$K$",
        )
    if name == "intermittency":
        return (
            SweepOmegaFixedK(
                k_fixed=1.2, omega_start=0.27221, omega_end=0.27235, omega_points=steps
            ),
            "omega",
            r"$\Omega$",
        )
    if name == "quasiperiodic":
        return (
            SweepKIrrationalW(
                k_start=0.0, k_end=1.2, R=GOLDEN_MEAN, depth=13, k_points=steps
            ),
            "k",
            r"$K$",
        )
    if name == "golden-mean":
        return (
            SweepKFixedOmega(omega_fixed=GOLDEN_MEAN, k_start=0.0, k_end=2.0, k_points=steps),
            "k",
            r"$K$",
        )
    if name == "arnold-tongue":
        return (
            SweepKFixedW(k_start=0.0, k_end=2.5, p=2, q=3, k_points=steps),
            "k",
            r"$K$",
        )
    if name == "devils-staircase":
        return (
            SweepOmegaFixedK(k_fixed=0.8, omega_start=0.0, omega_end=1.0, omega_points=steps),
            "omega",
            r"$\Omega$",
        )
    raise ValueError(f"Unknown preset: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify routes to chaos along a circle-map parameter sweep."
    )
    parser.add_argument(
        "--preset",
        choices=[
            "omega-sweep",
            "period-doubling",
            "intermittency",
            "quasiperiodic",
            "golden-mean",
            "arnold-tongue",
            "devils-staircase",
        ],
        default="omega-sweep",
        help="Predefined parameter-sweep scenario (default: omega-sweep).",
    )
    parser.add_argument("--steps", type=int, default=1000, help="Number of parameter steps.")
    parser.add_argument("--samples", type=int, default=3000, help="Trajectory length N per step.")
    parser.add_argument(
        "--transient", type=int, default=5000, help="Initial transient settling iterations."
    )
    parser.add_argument(
        "--continuation-settling",
        type=int,
        default=500,
        help="Settling iterations per continuation step.",
    )
    parser.add_argument("--seed", type=int, default=42, help="NumPy random seed.")
    parser.add_argument(
        "--lang",
        choices=["en", "de"],
        default="en",
        help="Legend label language (default: en).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to save the bifurcation diagram (e.g. output.png).",
    )
    parser.add_argument("--dpi", type=int, default=180, help="DPI when saving figure.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    strategy, sweep_var, xlabel = build_preset(args.preset, args.steps)
    pipeline = SimulationPipeline(
        strategy=strategy,
        datapoints_per_parameter=args.samples,
        transient_iterations=args.transient,
        use_continuation=True,
        continuation_settling_time=args.continuation_settling,
    )

    config = ClassifierConfig(
        n_samples=args.samples,
        max_period=256,
        quasiperiodic_min_coverage=0.8,
        start_laminare_len=args.samples / 50.0,
        end_laminare_len=args.samples / 150.0,
        crisis_expansion_threshold=1.1,
        zero_one_n_c=50,
        chaos_k_threshold=0.2,
    )
    classifier = ChaosRouteClassifier(config)
    diagram = BifurcationDiagram()

    last_para = 0.0
    total_steps = strategy.get_steps()
    for i, (trajectory, omega, k) in enumerate(pipeline.next_trajectory(x0=0.12345)):
        para = omega if sweep_var == "omega" else k
        last_para = para

        if i % max(1, total_steps // 20) == 0:
            print(f"Step {i}/{total_steps} (K={k:.4f}, Omega={omega:.4f})")

        classifier.step(trajectory, para)
        diagram.add_trajectory(trajectory[: min(1000, len(trajectory))], para)

    transitions = classifier.get_transitions(final_para=last_para)
    labels = STATE_LABELS_DE if args.lang == "de" else STATE_LABELS_EN
    plot_classified_transitions(diagram, transitions, labels=labels, verbose=True)

    if args.output is not None:
        saved = diagram.save(args.output, dpi=args.dpi, xlabel=xlabel)
        print(f"Saved bifurcation diagram to {saved}")

    if not args.no_show:
        diagram.draw(xlabel=xlabel, show=True)


if __name__ == "__main__":
    main()
