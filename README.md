# ChaosRouteClassifier

Automated classification of the four classical **routes to chaos** from time series of the 1D sine circle map.

Developed as part of an interdisciplinary Bachelor's thesis in Computer Science and Physics at **TU Darmstadt** (*"Automatisierte Klassifikation der Wege ins Chaos über Zeitreihenanalyse der Kreisabbildung"*).

![Classified bifurcation diagram](docs/images/example_omega_sweep.png)

## Overview

Given a sequence of trajectories sampled along a control-parameter sweep of the circle map

$$\theta_{n+1} = \left(\theta_n + \Omega - \frac{K}{2\pi}\sin(2\pi\theta_n)\right) \bmod 1,$$

`ChaosRouteClassifier` automatically detects dynamical regimes and transitions across all four classical routes to chaos:

1. **Period-Doubling Cascade (`CASCADE`)** — Identified via Blackman–Harris windowed FFT harmonic analysis (`RegularDynamics`) tracking successive period doublings ($p \to 2p$).
2. **Intermittency (`INTERMITTENCY`)** — Detected by measuring the mean length of laminar phases relative to the preceding reference period (`get_average_laminar_length_p_step`).
3. **Quasiperiodicity (`QUASIPERIODIC`)** — Identified when spectral peaks match integer linear combinations of two incommensurate base frequencies and phase-space coverage exceeds a threshold.
4. **Crises (`CRISIS`)** — Detected via sudden expansion of occupied phase-space coverage (`space_coverage`) out of a chaotic regime.
5. **Chaos Verification (`CHAOS` / `UNKNOWN`)** — Transitions into chaotic states are cross-checked with the Gottwald–Melbourne **0-1 test for chaos** (`ChaosZeroOneTest`).

## Architecture

The classifier uses a stateful **Chain of Responsibility** design where each trajectory passes sequentially through specialized `CheckInstance` stages before optional 0-1-test verification:

```mermaid
classDiagram
direction TB

    class ChaosRouteClassifier {
        - config : ClassifierConfig
        - memory : AutomatonMemory
        - check_chain : List~CheckInstance~
        - chaos_verification : ChaosVerification
        - _transitions : List
        + step(trajectory, para) DynamicsState
        + get_transitions(final_para) List
        - _handle_transition(new_state, info, data, para) DynamicsState
    }

    class ClassifierConfig {
        + n_samples : int
        + max_period : int
        + quasiperiodic_min_coverage : float
        + start_laminare_len : float
        + end_laminare_len : float
        + crisis_expansion_threshold : float
        + zero_one_n_c : int
        + chaos_k_threshold : float
    }

    class AutomatonMemory {
        + last_dynamic : DynamicsState
        + last_period : int
        + last_cascade_period : int
        + last_space_coverage : float
        + cascade_detected : bool
        + steps_in_chaos : int
        + update(period, new_state, coverage)
    }

    class ClassificationData {
        + trajectory : ndarray
        + cos : ndarray
        + period : int
        + space_coverage : float
    }

    class CheckInstance {
        <<abstract>>
        # config : ClassifierConfig
        + check(data, memory)* Optional~Tuple~
    }

    class PeriodicityCheck
    class IntermittencyCheck
    class QuasiperiodicityCheck
    class CrisisCheck
    class ChaosVerification

    class DynamicsState {
        <<enumeration>>
        PERIODIC
        CASCADE
        QUASIPERIODIC
        INTERMITTENCY
        CRISIS
        CHAOS
        UNKNOWN
        END
    }

    ChaosRouteClassifier o-- "1" ClassifierConfig
    ChaosRouteClassifier o-- "1" AutomatonMemory
    ChaosRouteClassifier o-- "4" CheckInstance : check_chain
    ChaosRouteClassifier o-- "1" ChaosVerification
    ChaosRouteClassifier ..> ClassificationData : creates

    CheckInstance <|-- PeriodicityCheck
    CheckInstance <|-- IntermittencyCheck
    CheckInstance <|-- QuasiperiodicityCheck
    CheckInstance <|-- CrisisCheck

    AutomatonMemory --> DynamicsState : last_dynamic
```

## Installation

Python 3.10+ is required.

```bash
git clone https://github.com/MrNoName242002/ChaosRouteClassifier.git
cd ChaosRouteClassifier
pip install -e .
```

Or install only the runtime dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run a Classified Parameter Sweep (CLI)

Several predefined scenarios from the thesis are available as presets:

```bash
# Full Omega sweep at K = 4.6 (shows cascades, intermittency, crises, chaos)
python scripts/run_classification.py --preset omega-sweep --output output/omega_sweep.png

# Period-doubling cascade and crisis at Omega = 0.5
python scripts/run_classification.py --preset period-doubling

# Type-I intermittency near the period-5 window (K = 1.2)
python scripts/run_classification.py --preset intermittency

# Quasiperiodic golden-mean route via continued-fraction winding-number tracking
python scripts/run_classification.py --preset quasiperiodic
```

Use `--help` to see all presets (`omega-sweep`, `period-doubling`, `intermittency`, `quasiperiodic`, `golden-mean`, `arnold-tongue`, `devils-staircase`) and options (`--steps`, `--samples`, `--lang de`, `--no-show`).

### 2. Python API

```python
import numpy as np
from chaos_route_classifier import (
    BifurcationDiagram,
    ChaosRouteClassifier,
    ClassifierConfig,
    SimulationPipeline,
    SweepKFixedOmega,
    plot_classified_transitions,
)

np.random.seed(42)

strategy = SweepKFixedOmega(omega_fixed=0.5, k_start=1.85, k_end=1.95, k_points=500)
pipeline = SimulationPipeline(
    strategy=strategy,
    datapoints_per_parameter=3000,
    transient_iterations=5000,
    continuation_settling_time=500,
    use_continuation=True,
)

classifier = ChaosRouteClassifier(ClassifierConfig(n_samples=3000))
diagram = BifurcationDiagram("Period-Doubling & Crisis")

for trajectory, omega, k in pipeline.next_trajectory(x0=0.12345):
    classifier.step(trajectory, para=k)
    diagram.add_trajectory(trajectory[:500], k)

transitions = classifier.get_transitions(final_para=k)
plot_classified_transitions(diagram, transitions)
diagram.draw(xlabel=r"$K$")
```

### 3. Additional Tools & Evaluation Scripts

- **Evaluation benchmarks** (FFT vs. Lyapunov ground truth, intermittency scaling, Youden-index threshold optimization, $N_c$ Pareto analysis):
  ```bash
  python scripts/evaluate_classifier.py --experiment fft-vs-lyapunov
  python scripts/evaluate_classifier.py --experiment intermittency-scaling
  python scripts/evaluate_classifier.py --experiment youden-threshold
  python scripts/evaluate_classifier.py --experiment nc-pareto
  ```
- **Analytical Feigenbaum bifurcation solver** (exact flip bifurcations via `scipy.optimize.fsolve`):
  ```bash
  python scripts/feigenbaum_solver.py --base-m 2 --base-p 1 --doublings 10
  ```
- **Interactive cobweb & time-series explorer** (Matplotlib slider GUI for Mod / Lift modes):
  ```bash
  python scripts/interactive_cobweb.py
  ```

## Project Structure

```text
├── src/chaos_route_classifier/
│   ├── __init__.py       # Public package exports
│   ├── classifier.py     # Chain-of-Responsibility state machine & config
│   ├── detectors.py      # FFT RegularDynamics detector & 0-1 chaos test
│   ├── metrics.py        # Space coverage, laminar phase length, entropies
│   ├── pipeline.py       # Circle map & parameter-sweep strategies
│   └── plotting.py       # Bifurcation diagram & regime overlay plotting
├── scripts/
│   ├── run_classification.py   # CLI runner for classified parameter sweeps
│   ├── evaluate_classifier.py  # Benchmark & threshold evaluation suite
│   ├── feigenbaum_solver.py    # Analytical period-doubling cascade solver
│   └── interactive_cobweb.py   # Interactive cobweb / time-series GUI
├── tests/
│   └── test_classifier.py      # Unit & integration tests
├── docs/
│   ├── architecture.mmd        # Mermaid UML class diagram
│   └── images/                 # Documentation preview figures
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Running Tests

```bash
pytest
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
