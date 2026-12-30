"""Analytical solver for period-doubling bifurcation points and Feigenbaum's delta."""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np
from scipy.optimize import fsolve

FEIGENBAUM_DELTA = 4.6692016091


def circle_map_lift(x: float, k: float, omega: float) -> float:
    """Lifted circle map F(x) = x + omega - (K / (2*pi)) * sin(2*pi*x)."""
    return x + omega - (k / (2.0 * np.pi)) * np.sin(2.0 * np.pi * x)


def circle_map_derivative(x: float, k: float) -> float:
    """First derivative dF/dx = 1 - K * cos(2*pi*x)."""
    return 1.0 - k * np.cos(2.0 * np.pi * x)


def solve_bifurcation(
    m: int,
    p: int,
    omega: float,
    guess_x: np.ndarray,
    guess_k: float,
) -> Tuple[np.ndarray, float]:
    """Solve for the exact period-doubling bifurcation point (Floquet multiplier = -1)."""

    def system(variables: np.ndarray) -> np.ndarray:
        x = variables[:-1]
        k = variables[-1]
        eqs = np.zeros(m + 1)

        # Cycle condition: x_{i+1} = F(x_i)
        for i in range(m - 1):
            eqs[i] = x[i + 1] - circle_map_lift(x[i], k, omega)

        # Periodic boundary condition after m steps and p rotations
        eqs[m - 1] = (x[0] + p) - circle_map_lift(x[-1], k, omega)

        # Flip bifurcation stability condition: product of derivatives == -1
        prod = 1.0
        for i in range(m):
            prod *= circle_map_derivative(x[i], k)
        eqs[m] = prod + 1.0
        return eqs

    guess = np.append(guess_x, guess_k)
    result = fsolve(system, guess, xtol=1e-12)
    return result[:-1], float(result[-1])


def run_cascade(
    base_m: int = 2,
    base_p: int = 1,
    omega: float | None = None,
    k_guess: float = 1.41,
    num_doublings: int = 10,
) -> None:
    """Track successive period-doubling bifurcations and estimate Feigenbaum's delta."""
    omega_val = base_p / base_m if omega is None else omega

    print("--- FEIGENBAUM PERIOD-DOUBLING CASCADE ---")
    print(f"Omega:        {omega_val}")
    print(f"Base cycle:   period {base_m} ({base_p} rotations)")
    print(f"Doublings:    {num_doublings}\n")

    current_m = base_m
    current_p = base_p
    guess_x = np.array([i * current_p / current_m for i in range(current_m)])
    guess_k = k_guess
    k_history = []

    for step in range(1, num_doublings + 1):
        target_m = current_m * 2
        print(f"Solving bifurcation {current_m} -> {target_m} ... ", end="")
        try:
            x_sol, k_sol = solve_bifurcation(current_m, current_p, omega_val, guess_x, guess_k)
            k_history.append(k_sol)
            print(f"K = {k_sol:.10f}")
        except Exception as exc:
            print(f"\nSolver failed: {exc}")
            break

        if step < num_doublings:
            guess_x = np.concatenate([x_sol, x_sol + current_p])
            if len(k_history) >= 2:
                delta_k = (k_history[-1] - k_history[-2]) / FEIGENBAUM_DELTA
                guess_k = k_sol + delta_k
            else:
                guess_k = k_sol + 0.02

            current_m *= 2
            current_p *= 2

    if len(k_history) >= 3:
        delta_est = (k_history[-2] - k_history[-3]) / (k_history[-1] - k_history[-2])
        k_inf = k_history[-1] + (k_history[-1] - k_history[-2]) / (FEIGENBAUM_DELTA - 1.0)
        print("\n--- RESULTS ---")
        print(f"Estimated Feigenbaum delta: {delta_est:.6f} (theory: {FEIGENBAUM_DELTA:.6f})")
        print(f"Accumulation point K_inf:   {k_inf:.10f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analytically compute period-doubling bifurcations of the circle map."
    )
    parser.add_argument("--base-m", type=int, default=2, help="Base cycle period m (default: 2).")
    parser.add_argument("--base-p", type=int, default=1, help="Base rotation count p (default: 1).")
    parser.add_argument("--omega", type=float, default=None, help="Fixed Omega (default: p / m).")
    parser.add_argument("--k-guess", type=float, default=1.41, help="Initial K guess (default: 1.41).")
    parser.add_argument("--doublings", type=int, default=10, help="Number of doublings to track.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cascade(
        base_m=args.base_m,
        base_p=args.base_p,
        omega=args.omega,
        k_guess=args.k_guess,
        num_doublings=args.doublings,
    )
