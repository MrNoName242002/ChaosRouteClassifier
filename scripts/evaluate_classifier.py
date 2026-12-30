"""Evaluation benchmarks for the FFT detector, intermittency scaling, and 0-1 test parameters."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chaos_route_classifier import (
    ChaosZeroOneTest,
    RegularDynamics,
    SimulationPipeline,
    SweepKFixedOmega,
    SweepKIrrationalW,
    SweepOmegaFixedK,
    get_average_laminar_length_p_step,
)

GOLDEN_MEAN = (np.sqrt(5.0) - 1.0) / 2.0


def circle_map_derivative(x: np.ndarray, k: float) -> np.ndarray:
    """Analytical derivative ``dF/dtheta = 1 - K * cos(2*pi*theta)`` of circle map M1."""
    return 1.0 - k * np.cos(2.0 * np.pi * x)


def compute_lyapunov(trajectory: np.ndarray, k: float) -> float:
    """Estimate the 1D Lyapunov exponent along a trajectory."""
    derivs = np.maximum(np.abs(circle_map_derivative(trajectory, k)), 1e-12)
    return float(np.mean(np.log(derivs)))


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec * 100.0, rec * 100.0, f1 * 100.0


def calculate_youden_threshold(
    y_true: np.ndarray, scores: np.ndarray
) -> Tuple[float, float, float, float]:
    """Find the optimal threshold maximizing Youden's J statistic (TPR - FPR)."""
    desc_idx = np.argsort(scores)[::-1]
    y_sorted = y_true[desc_idx]
    s_sorted = scores[desc_idx]

    distinct_mask = np.r_[np.diff(s_sorted) != 0, True]
    threshold_idxs = np.where(distinct_mask)[0]

    total_pos = int(np.sum(y_true))
    total_neg = len(y_true) - total_pos
    if total_pos == 0 or total_neg == 0:
        return 0.5, 0.0, 0.0, 0.0

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    tpr = tps / total_pos
    fpr = fps / total_neg
    youden_j = tpr - fpr
    opt_idx = int(np.argmax(youden_j))

    return (
        float(s_sorted[threshold_idxs[opt_idx]]),
        float(youden_j[opt_idx]),
        float(tpr[opt_idx]),
        float(fpr[opt_idx]),
    )


def eval_fft_vs_lyapunov(
    points: int, samples: int, output: Optional[Path], show: bool
) -> None:
    """Evaluate RegularDynamics FFT classification against analytical Lyapunov ground truth."""
    strategy = SweepKFixedOmega(GOLDEN_MEAN, 0.0, 2.0, k_points=points)
    pipeline = SimulationPipeline(
        strategy=strategy,
        datapoints_per_parameter=samples,
        transient_iterations=3000,
        use_continuation=True,
        continuation_settling_time=1000,
    )
    detector = RegularDynamics()

    counts = {
        "true_q": 0, "true_p": 0, "true_c": 0,
        "tp_q": 0, "fp_q": 0, "fn_q": 0,
        "tp_p": 0, "fp_p": 0, "fn_p": 0,
        "tp_c": 0, "fp_c": 0, "fn_c": 0,
    }

    for i, (trajectory, omega, k) in enumerate(pipeline.next_trajectory(x0=0.12345)):
        if i % max(1, points // 10) == 0:
            print(f"Step {i}/{points} (K={k:.4f})")

        lya = compute_lyapunov(trajectory, k)
        is_true_q = math.isclose(lya, 0.0, abs_tol=1e-3)
        is_true_p = lya < -1e-3

        freqs = detector.analyze(np.cos(2.0 * np.pi * trajectory))
        period, _ = detector.classify(freqs, n_samples=len(trajectory))

        is_pred_q = period == 0
        is_pred_p = period > 0
        is_pred_c = period == -1

        if is_true_q:
            counts["true_q"] += 1
            if is_pred_q:
                counts["tp_q"] += 1
            else:
                counts["fn_q"] += 1
                if is_pred_p:
                    counts["fp_p"] += 1
                elif is_pred_c:
                    counts["fp_c"] += 1
        elif is_true_p:
            counts["true_p"] += 1
            if is_pred_p:
                counts["tp_p"] += 1
            else:
                counts["fn_p"] += 1
                if is_pred_q:
                    counts["fp_q"] += 1
                elif is_pred_c:
                    counts["fp_c"] += 1
        else:
            counts["true_c"] += 1
            if is_pred_c:
                counts["tp_c"] += 1
            else:
                counts["fn_c"] += 1
                if is_pred_q:
                    counts["fp_q"] += 1
                elif is_pred_p:
                    counts["fp_p"] += 1

    pq, rq, f1q = _prf(counts["tp_q"], counts["fp_q"], counts["fn_q"])
    pp, rp, f1p = _prf(counts["tp_p"], counts["fp_p"], counts["fn_p"])
    pc, rc, f1c = _prf(counts["tp_c"], counts["fp_c"], counts["fn_c"])

    print("\n--- Evaluation Results (FFT vs. Lyapunov Exponent) ---")
    print(
        f"Ground truth share - Periodic: {counts['true_p'] / points:.3f}, "
        f"Quasiperiodic: {counts['true_q'] / points:.3f}, "
        f"Chaotic: {counts['true_c'] / points:.3f}"
    )
    print(f"Periodic      -> Precision: {pp:.2f}%, Recall: {rp:.2f}%, F1: {f1p:.2f}%")
    print(f"Quasiperiodic -> Precision: {pq:.2f}%, Recall: {rq:.2f}%, F1: {f1q:.2f}%")
    print(f"Chaotic       -> Precision: {pc:.2f}%, Recall: {rc:.2f}%, F1: {f1c:.2f}%")

    labels = ["Precision", "Recall", "F1-Score"]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = [
        ax.bar(x - width, [pp, rp, f1p], width, label="Periodic", color="tab:blue"),
        ax.bar(x, [pq, rq, f1q], width, label="Quasiperiodic", color="tab:green"),
        ax.bar(x + width, [pc, rc, f1c], width, label="Chaotic", color="tab:red"),
    ]
    for group in bars:
        for rect in group:
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )

    ax.set_ylabel("%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend(loc="lower left")
    fig.tight_layout()

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight")
        print(f"Saved evaluation plot to {output}")
    if show:
        plt.show()
    plt.close(fig)


def eval_intermittency_scaling(
    points: int, samples: int, output: Optional[Path], show: bool
) -> None:
    """Verify Type-I intermittency scaling law <L> ~ |Omega - Omega_c|^{-1/2}."""
    strategy = SweepOmegaFixedK(
        k_fixed=1.2, omega_start=0.27228, omega_end=0.27235, omega_points=points
    )
    pipeline = SimulationPipeline(
        strategy=strategy,
        datapoints_per_parameter=samples,
        transient_iterations=3000,
        use_continuation=True,
        continuation_settling_time=1000,
    )

    period = 5
    omegas, laminars = [], []
    for i, (trajectory, omega, _) in enumerate(pipeline.next_trajectory(x0=0.12345)):
        if i % max(1, points // 10) == 0:
            print(f"Step {i}/{points} (Omega={omega:.6f})")
        omegas.append(omega)
        laminars.append(get_average_laminar_length_p_step(trajectory, period))

    omega_arr = np.array(omegas)
    lam_arr = np.array(laminars)
    bif_mask = lam_arr < 0.95 * samples
    if not np.any(bif_mask):
        print("No intermittency onset detected in this sweep range.")
        return

    bif_idx = int(np.argmax(bif_mask))
    omega_bif = omega_arr[bif_idx - 1] if bif_idx > 0 else omega_arr[0]
    print(f"Detected bifurcation onset at Omega ~ {omega_bif:.6f} (index {bif_idx})")

    eps = np.abs(omega_arr[bif_idx:] - omega_bif)
    lam_post = lam_arr[bif_idx:]
    valid = (eps > 0) & (lam_post > 0)
    log_eps = np.log10(eps[valid])
    log_lam = np.log10(lam_post[valid])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(log_eps, log_lam, s=8, alpha=0.45, color="gray", label="Measured")
    fit_x = np.linspace(log_eps.min(), log_eps.max(), 200)
    ref_y = np.median(log_lam) - 0.5 * (fit_x - np.median(log_eps))
    ax.plot(fit_x, ref_y, "b--", lw=1.5, label=r"Theory: $\alpha = -0.5$")
    ax.set_xlabel(r"$\log_{10}(|\Omega - \Omega_c|)$")
    ax.set_ylabel(r"$\log_{10}(\overline{L})$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def eval_youden_threshold(
    points: int, samples: int, output: Optional[Path], show: bool
) -> None:
    """Optimize the 0-1 test threshold K_th using Youden's J index against Lyapunov exponents."""
    strategy = SweepOmegaFixedK(
        k_fixed=1.2, omega_start=0.27221, omega_end=0.27235, omega_points=points
    )
    pipeline = SimulationPipeline(
        strategy=strategy,
        datapoints_per_parameter=samples,
        transient_iterations=5000,
        use_continuation=True,
        continuation_settling_time=500,
    )

    params, lyaps, k_vals = [], [], []
    for i, (trajectory, omega, k) in enumerate(pipeline.next_trajectory(x0=0.12345)):
        if i % max(1, points // 10) == 0:
            print(f"Step {i}/{points} (Omega={omega:.6f})")

        cos_sig = np.cos(2.0 * np.pi * trajectory)
        k_01 = ChaosZeroOneTest(cos_sig - np.mean(cos_sig)).test_random_c(55)
        params.append(omega)
        lyaps.append(compute_lyapunov(trajectory, k))
        k_vals.append(k_01)

    param_arr = np.array(params)
    lyap_arr = np.array(lyaps)
    k_arr = np.array(k_vals)
    y_true = (lyap_arr > 5e-3).astype(int)

    opt_k, best_j, best_tpr, best_fpr = calculate_youden_threshold(y_true, k_arr)
    print(f"Optimal K_th={opt_k:.4f} | Youden J={best_j:.4f} | TPR={best_tpr:.4f} | FPR={best_fpr:.4f}")

    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax2 = ax1.twinx()
    ax1.plot(param_arr, lyap_arr, color="tab:blue", alpha=0.8, lw=1.2, label=r"Lyapunov $\lambda$")
    ax1.axhline(0, color="gray", ls="--", lw=0.8)
    ax1.set_ylabel(r"$\lambda$", color="tab:blue")
    ax1.set_xlabel(r"Control parameter $\Omega$")
    ax1.grid(alpha=0.3)

    ax2.plot(param_arr, k_arr, color="tab:red", alpha=0.65, lw=1.2, label=r"0-1 test $K$")
    ax2.axhline(opt_k, color="black", ls=":", lw=1.4, label=fr"$K_{{th}}={opt_k:.2f}$")
    ax2.set_ylabel(r"0-1 test $K$", color="tab:red")
    ax2.legend(loc="upper left")
    fig.tight_layout()

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def eval_nc_pareto(samples: int, output: Optional[Path], show: bool) -> None:
    """Pareto trade-off study for the number of random c frequencies N_c in the 0-1 test."""
    nc_list = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    nc_ref = 500
    num_seeds = 30
    alpha = 0.70

    strategies = [
        SweepKIrrationalW(1.1, 1.1, GOLDEN_MEAN, 13, k_points=1),
        SweepKFixedOmega(omega_fixed=0.27229, k_start=1.2, k_end=1.2, k_points=1),
        SweepKFixedOmega(omega_fixed=0.5, k_start=1.9, k_end=1.9, k_points=1),
        SweepKFixedOmega(omega_fixed=0.5, k_start=5.0, k_end=5.0, k_points=1),
    ]

    prepared, k_refs = [], []
    for strat in strategies:
        pipe = SimulationPipeline(
            strategy=strat,
            datapoints_per_parameter=samples,
            transient_iterations=5000,
            use_continuation=False,
        )
        traj = next(pipe.next_trajectory(x0=0.12345))[0]
        cos_sig = np.cos(2.0 * np.pi * traj)
        zo = ChaosZeroOneTest(cos_sig - np.mean(cos_sig))
        np.random.seed(42)
        k_refs.append(zo.test_random_c(nc_ref))
        prepared.append(zo)

    k_refs_arr = np.array(k_refs)
    mae_means, time_means = [], []
    for nc in nc_list:
        seed_maes = []
        t0 = time.perf_counter()
        for seed in range(num_seeds):
            np.random.seed(seed)
            run_vals = np.array([zo.test_random_c(nc) for zo in prepared])
            seed_maes.append(float(np.mean(np.abs(run_vals - k_refs_arr))))
        elapsed = time.perf_counter() - t0
        mae_means.append(float(np.mean(seed_maes)))
        time_means.append(elapsed / num_seeds)

    mae_arr = np.array(mae_means)
    time_arr = np.array(time_means)
    norm_mae = (mae_arr - mae_arr.min()) / (mae_arr.max() - mae_arr.min() + 1e-12)
    norm_time = (time_arr - time_arr.min()) / (time_arr.max() - time_arr.min() + 1e-12)
    costs = alpha * norm_mae + (1.0 - alpha) * norm_time
    best_nc = nc_list[int(np.argmin(costs))]

    print(f"{'Nc':<6} | {'MAE':<10} | {'Runtime [s]':<12} | {'Cost':<8}")
    for nc, mae, rt, cost in zip(nc_list, mae_arr, time_arr, costs):
        tag = " <-- OPT" if nc == best_nc else ""
        print(f"{nc:<6} | {mae:<10.5f} | {rt:<12.5f} | {cost:<8.4f}{tag}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(nc_list, mae_arr, marker="o", color="tab:red")
    ax.set_xlabel(r"$N_c$")
    ax.set_ylabel("MAE", color="tab:red")
    ax.grid(True, ls="--", alpha=0.5)

    ax_twin = ax.twinx()
    ax_twin.plot(nc_list, time_arr, marker="s", ls="--", color="tab:blue")
    ax_twin.set_ylabel("Runtime [s]", color="tab:blue")
    ax.axvline(best_nc, color="green", ls=":", lw=2, label=fr"$N_c^*={best_nc}$")
    ax.legend(loc="upper left")
    fig.tight_layout()

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChaosRouteClassifier evaluation experiments.")
    parser.add_argument(
        "--experiment",
        choices=["fft-vs-lyapunov", "intermittency-scaling", "youden-threshold", "nc-pareto"],
        default="fft-vs-lyapunov",
        help="Evaluation experiment to execute.",
    )
    parser.add_argument("--points", type=int, default=1000, help="Number of parameter sweep steps.")
    parser.add_argument("--samples", type=int, default=5000, help="Trajectory length N.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output plot path.")
    parser.add_argument("--no-show", action="store_true", help="Skip interactive plot display.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    show = not args.no_show
    if args.experiment == "fft-vs-lyapunov":
        eval_fft_vs_lyapunov(args.points, args.samples, args.output, show)
    elif args.experiment == "intermittency-scaling":
        eval_intermittency_scaling(args.points, args.samples, args.output, show)
    elif args.experiment == "youden-threshold":
        eval_youden_threshold(args.points, args.samples, args.output, show)
    elif args.experiment == "nc-pareto":
        eval_nc_pareto(args.samples, args.output, show)


if __name__ == "__main__":
    main()
