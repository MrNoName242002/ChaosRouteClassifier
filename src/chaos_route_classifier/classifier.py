"""Stateful Chain-of-Responsibility classifier for routes to chaos.

Analyzes trajectories produced along a parameter sweep step-by-step and
identifies transitions across the four classical routes to chaos:
period-doubling cascades, quasiperiodicity, intermittency, and crises.

Architecture::

    ChaosRouteClassifier
    ├── check_chain: List[CheckInstance]
    │   ├── PeriodicityCheck      (Stage 1)
    │   ├── IntermittencyCheck    (Stage 2)
    │   ├── QuasiperiodicityCheck (Stage 3)
    │   └── CrisisCheck           (Stage 4)
    ├── chaos_verification: ChaosVerification (Stage 5)
    └── memory: AutomatonMemory
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from .detectors import ChaosZeroOneTest, RegularDynamics
from .metrics import get_average_laminar_length_p_step, space_coverage


class DynamicsState(Enum):
    """Possible dynamical states recognized by the state machine."""

    PERIODIC = 1
    CASCADE = 2
    QUASIPERIODIC = 3
    INTERMITTENCY = 4
    CRISIS = 5
    UNKNOWN = 6
    END = 7
    CHAOS = 8


@dataclass
class ClassifierConfig:
    """Centralized thresholds and parameters for ``ChaosRouteClassifier``."""

    n_samples: int = 3000
    max_period: int = 256

    # Quasiperiodicity
    quasiperiodic_min_coverage: float = 0.8

    # Intermittency
    start_laminare_len: Optional[float] = None
    end_laminare_len: Optional[float] = None

    # Crisis
    crisis_expansion_threshold: float = 1.1

    # 0-1 test for chaos
    zero_one_n_c: int = 50
    chaos_k_threshold: float = 0.2

    def __post_init__(self) -> None:
        if self.start_laminare_len is None:
            self.start_laminare_len = self.n_samples / 50.0
        if self.end_laminare_len is None:
            self.end_laminare_len = self.n_samples / 150.0


@dataclass
class AutomatonMemory:
    """State carried across consecutive parameter-sweep steps."""

    last_dynamic: DynamicsState = DynamicsState.UNKNOWN
    last_period: Optional[int] = None
    last_cascade_period: Optional[int] = None
    last_space_coverage: Optional[float] = None
    cascade_detected: bool = False
    steps_in_chaos: int = 0

    def update(
        self,
        period: int,
        new_state: DynamicsState,
        current_space_coverage: Optional[float],
    ) -> None:
        """Update memory after classifying a parameter step."""
        if period > 0:
            self.last_period = period
            self.steps_in_chaos = 0
        elif new_state == DynamicsState.CHAOS:
            self.steps_in_chaos += 1
            if self.steps_in_chaos > 10:
                self.last_period = None
        elif new_state == DynamicsState.QUASIPERIODIC:
            self.last_period = None

        self.last_space_coverage = current_space_coverage


@dataclass
class ClassificationData:
    """Per-step context shared across all check instances."""

    trajectory: np.ndarray
    cos: np.ndarray
    period: int
    space_coverage: float


class CheckInstance(ABC):
    """Abstract base class for one stage in the classification chain."""

    def __init__(self, config: ClassifierConfig):
        self.config = config

    @abstractmethod
    def check(
        self,
        classification_data: ClassificationData,
        memory: AutomatonMemory,
    ) -> Optional[Tuple[DynamicsState, object]]:
        """Evaluate whether this stage applies to the current step.

        Returns ``(DynamicsState, info)`` on match or ``None`` to pass to the next stage.
        """


class PeriodicityCheck(CheckInstance):
    """Stage 1: Detect periodic orbits and period-doubling cascades."""

    def check(
        self,
        classification_data: ClassificationData,
        memory: AutomatonMemory,
    ) -> Optional[Tuple[DynamicsState, object]]:
        if classification_data.period <= 0:
            return None

        if memory.last_dynamic == DynamicsState.CASCADE:
            if (
                classification_data.period == memory.last_period
                or classification_data.period == memory.last_period * 2
            ):
                new_state = DynamicsState.CASCADE
            else:
                new_state = DynamicsState.PERIODIC
        else:
            if memory.last_period and classification_data.period == memory.last_period * 2:
                new_state = DynamicsState.CASCADE
            else:
                new_state = DynamicsState.PERIODIC

        if new_state == DynamicsState.CASCADE:
            memory.cascade_detected = True
        elif new_state == DynamicsState.PERIODIC:
            memory.cascade_detected = False

        return new_state, classification_data.period


class IntermittencyCheck(CheckInstance):
    """Stage 2: Detect intermittency via average laminar phase length."""

    def check(
        self,
        classification_data: ClassificationData,
        memory: AutomatonMemory,
    ) -> Optional[Tuple[DynamicsState, object]]:
        if memory.cascade_detected or memory.last_period is None:
            return None

        laminar_len = get_average_laminar_length_p_step(
            classification_data.trajectory, memory.last_period
        )

        if memory.last_dynamic == DynamicsState.INTERMITTENCY:
            threshold = self.config.end_laminare_len
        else:
            threshold = self.config.start_laminare_len

        if threshold < laminar_len < len(classification_data.trajectory):
            return DynamicsState.INTERMITTENCY, laminar_len

        return None


class QuasiperiodicityCheck(CheckInstance):
    """Stage 3: Confirm quasiperiodicity via spectral peaks and phase-space coverage."""

    def check(
        self,
        classification_data: ClassificationData,
        memory: AutomatonMemory,
    ) -> Optional[Tuple[DynamicsState, object]]:
        if classification_data.period != 0:
            return None

        if classification_data.space_coverage <= self.config.quasiperiodic_min_coverage:
            return None

        # Chattering protection: suppress quasiperiodicity immediately after chaos
        if memory.last_dynamic in {
            DynamicsState.CHAOS,
            DynamicsState.INTERMITTENCY,
            DynamicsState.CRISIS,
        }:
            return None

        return DynamicsState.QUASIPERIODIC, None


class CrisisCheck(CheckInstance):
    """Stage 4: Detect crises via abrupt expansion in phase-space coverage."""

    def check(
        self,
        classification_data: ClassificationData,
        memory: AutomatonMemory,
    ) -> Optional[Tuple[DynamicsState, object]]:
        if memory.last_space_coverage is None or memory.last_space_coverage <= 0:
            return None

        expansion_ratio = classification_data.space_coverage / memory.last_space_coverage
        if expansion_ratio <= self.config.crisis_expansion_threshold:
            return None

        if memory.last_dynamic not in {DynamicsState.CHAOS, DynamicsState.UNKNOWN}:
            return None

        return DynamicsState.CRISIS, expansion_ratio


class ChaosVerification:
    """Stage 5: Verify transitions into chaotic regimes using the 0-1 test for chaos."""

    def __init__(self, config: ClassifierConfig):
        self.config = config

    def verify(
        self,
        new_state: DynamicsState,
        info: object,
        classification_data: ClassificationData,
        memory: AutomatonMemory,
        is_transition: bool,
    ) -> Tuple[DynamicsState, object, bool]:
        """Cross-check a provisional chaotic state with the Gottwald–Melbourne 0-1 test."""
        zero_one = ChaosZeroOneTest(classification_data.cos)
        k_val = zero_one.test_random_c(self.config.zero_one_n_c)

        if k_val < self.config.chaos_k_threshold:
            if new_state != DynamicsState.INTERMITTENCY:
                new_state = DynamicsState.UNKNOWN
                info = k_val
                if memory.last_dynamic == DynamicsState.UNKNOWN:
                    is_transition = False
        elif new_state == DynamicsState.CHAOS:
            info = k_val

        return new_state, info, is_transition


class ChaosRouteClassifier:
    """State machine classifying dynamical regimes and routes to chaos along a sweep.

    Example::

        classifier = ChaosRouteClassifier(ClassifierConfig())
        for trajectory, omega, k in pipeline.next_trajectory(x0=0.12345):
            classifier.step(trajectory, para=omega)
        transitions = classifier.get_transitions(final_para=omega)
    """

    def __init__(self, config: Optional[ClassifierConfig] = None):
        self.config = config or ClassifierConfig()
        self.memory = AutomatonMemory()
        self._regular_dynamics = RegularDynamics()

        self.check_chain: List[CheckInstance] = [
            PeriodicityCheck(self.config),
            IntermittencyCheck(self.config),
            QuasiperiodicityCheck(self.config),
            CrisisCheck(self.config),
        ]
        self.chaos_verification = ChaosVerification(self.config)
        self._transitions: List[Tuple[DynamicsState, float, object]] = []

    def step(self, trajectory: np.ndarray, para: float) -> DynamicsState:
        """Classify a single trajectory at parameter value ``para`` and record transitions."""
        cos_signal = np.cos(2.0 * np.pi * trajectory)
        sorted_freqs = self._regular_dynamics.analyze(cos_signal)
        period, _ = self._regular_dynamics.classify(
            sorted_freqs,
            n_samples=len(trajectory),
            max_period=self.config.max_period,
        )
        cov = float(space_coverage(trajectory))

        classification_data = ClassificationData(
            trajectory=trajectory,
            cos=cos_signal,
            period=period,
            space_coverage=cov,
        )

        new_state: DynamicsState = DynamicsState.CHAOS
        info: object = None
        for check_instance in self.check_chain:
            result = check_instance.check(classification_data, self.memory)
            if result is not None:
                new_state, info = result
                break

        verified_state = self._handle_transition(new_state, info, classification_data, para)
        self.memory.update(period, verified_state, cov)
        return verified_state

    def get_transitions(
        self, final_para: float
    ) -> List[Tuple[DynamicsState, float, object]]:
        """Return all recorded state transitions terminated with an ``END`` marker."""
        return self._transitions + [(DynamicsState.END, final_para, None)]

    def _handle_transition(
        self,
        new_state: DynamicsState,
        info: object,
        classification_data: ClassificationData,
        para: float,
    ) -> DynamicsState:
        mem = self.memory

        is_transition = new_state != mem.last_dynamic
        if (
            not is_transition
            and new_state == DynamicsState.CASCADE
            and classification_data.period != mem.last_cascade_period
        ):
            is_transition = True

        if not is_transition:
            return new_state

        if new_state in {
            DynamicsState.CHAOS,
            DynamicsState.CRISIS,
            DynamicsState.INTERMITTENCY,
        }:
            new_state, info, is_transition = self.chaos_verification.verify(
                new_state, info, classification_data, mem, is_transition
            )

        if is_transition:
            self._transitions.append((new_state, para, info))
            mem.last_dynamic = new_state

            if new_state == DynamicsState.CASCADE:
                mem.last_cascade_period = classification_data.period

        return new_state
