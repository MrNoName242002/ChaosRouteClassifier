"""Visualization utilities for bifurcation diagrams, time series, and classification overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

from .classifier import DynamicsState

STATE_COLORS: Dict[DynamicsState, str] = {
    DynamicsState.PERIODIC: "#0072B2",
    DynamicsState.CASCADE: "#56B4E9",
    DynamicsState.QUASIPERIODIC: "#800080",
    DynamicsState.INTERMITTENCY: "#E6C200",
    DynamicsState.CHAOS: "#D50000",
    DynamicsState.CRISIS: "#000000",
    DynamicsState.UNKNOWN: "#00AA00",
}

STATE_LABELS_EN: Dict[DynamicsState, str] = {
    DynamicsState.PERIODIC: "Periodic",
    DynamicsState.CASCADE: "Period-doubling cascade",
    DynamicsState.QUASIPERIODIC: "Quasiperiodic",
    DynamicsState.INTERMITTENCY: "Intermittency",
    DynamicsState.CRISIS: "Crisis",
    DynamicsState.CHAOS: "Chaos",
    DynamicsState.UNKNOWN: "Unknown",
}

STATE_LABELS_DE: Dict[DynamicsState, str] = {
    DynamicsState.PERIODIC: "Periodisch",
    DynamicsState.CASCADE: "Periodenverdopplungskaskade",
    DynamicsState.QUASIPERIODIC: "Quasiperiodisch",
    DynamicsState.INTERMITTENCY: "Intermittenz",
    DynamicsState.CRISIS: "Krise",
    DynamicsState.CHAOS: "Chaos",
    DynamicsState.UNKNOWN: "Unbekannt",
}


class BifurcationDiagram:
    """Renders bifurcation diagrams with optional color-coded regime overlays."""

    def __init__(
        self,
        title: str = "",
        ax=None,
        live_update: bool = False,
        update_interval: int = 20,
        color: str = "blue",
        alpha: float = 0.15,
        markersize: float = 0.3,
        parameter_min: Optional[float] = None,
        parameter_max: Optional[float] = None,
        vertical: bool = False,
    ):
        self.live_update = live_update
        self.update_interval = update_interval
        self.counter = 0
        self.title = title
        self.alpha = alpha
        self.markersize = markersize
        self.x_min = parameter_min
        self.x_max = parameter_max
        self.vertical = vertical

        if self.live_update:
            plt.ion()

        if ax is None:
            self.fig, self.ax_plot = plt.subplots(figsize=(11, 7))
            self.is_embedded = False
        else:
            self.ax_plot = ax
            self.fig = ax.get_figure()
            self.is_embedded = True

        (self.line,) = self.ax_plot.plot(
            [],
            [],
            marker=".",
            markersize=markersize,
            color=color,
            linestyle="",
            alpha=alpha,
            rasterized=True,
        )

        if self.x_min is not None or self.x_max is not None:
            if self.vertical:
                self.ax_plot.set_ylim(bottom=self.x_min, top=self.x_max)
            else:
                self.ax_plot.set_xlim(left=self.x_min, right=self.x_max)

        self.x_data: List[np.ndarray] = []
        self.y_data: List[np.ndarray] = []

        if self.live_update and not self.is_embedded:
            plt.show(block=False)

    def add_trajectory(self, trajectory: np.ndarray, parameter: float) -> None:
        """Append trajectory points for a single control-parameter value."""
        param_vals = np.full(len(trajectory), parameter)

        if self.vertical:
            self.x_data.append(trajectory)
            self.y_data.append(param_vals)
        else:
            self.x_data.append(param_vals)
            self.y_data.append(trajectory)

        self.counter += 1
        if self.live_update and (self.counter % self.update_interval == 0):
            self._update_plot()

    def _update_plot(self) -> None:
        if not self.x_data:
            return

        all_x = np.concatenate(self.x_data)
        all_y = np.concatenate(self.y_data)

        self.line.set_data(all_x, all_y)
        self.ax_plot.relim()

        if self.vertical:
            scaley = self.x_min is None and self.x_max is None
            self.ax_plot.autoscale_view(scalex=True, scaley=scaley)
        else:
            scalex = self.x_min is None and self.x_max is None
            self.ax_plot.autoscale_view(scalex=scalex, scaley=True)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def _prepare_labels(self, xlabel: str = "Parameter", ylabel: str = r"$\theta_n$") -> None:
        if not self.ax_plot.get_xlabel():
            self.ax_plot.set_xlabel(xlabel)
        if not self.ax_plot.get_ylabel():
            self.ax_plot.set_ylabel(ylabel)
        if not self.ax_plot.get_title() and self.title:
            self.ax_plot.set_title(self.title)

        handles, labels = self.ax_plot.get_legend_handles_labels()
        if labels:
            self.ax_plot.legend(handles, labels, loc="upper left")

        if not self.is_embedded:
            self.fig.tight_layout()

    def save(
        self,
        filename: str | Path,
        dpi: int = 200,
        xlabel: str = "Parameter",
        ylabel: str = r"$\theta_n$",
    ) -> Path:
        """Render and save the bifurcation diagram to ``filename``."""
        output_path = Path(filename)
        if output_path.parent and str(output_path.parent) != ".":
            output_path.parent.mkdir(parents=True, exist_ok=True)

        self._update_plot()
        self._prepare_labels(xlabel, ylabel)
        self.fig.savefig(output_path, dpi=dpi)
        return output_path

    def draw(
        self,
        xlabel: str = "Parameter",
        ylabel: str = r"$\theta_n$",
        show: bool = True,
    ) -> None:
        """Finalize labels/legend and optionally display the plot window."""
        self._update_plot()
        self._prepare_labels(xlabel, ylabel)

        if self.live_update:
            plt.ioff()

        if show and not self.is_embedded:
            plt.show()

    def add_marker(
        self,
        parameter: float,
        label: Optional[str],
        color: str,
        linestyle: str = "--",
        linewidth: float = 1.2,
        alpha: float = 0.9,
    ) -> None:
        """Draw a reference line marking a bifurcation or crisis point."""
        if self.vertical:
            self.ax_plot.axhline(
                y=parameter,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
                label=label,
            )
        else:
            self.ax_plot.axvline(
                x=parameter,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
                label=label,
            )

    def color_range(
        self,
        param_start: float,
        param_end: float,
        color: str,
        label: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Recolor all plotted points inside ``[param_start, param_end]``."""
        if not self.x_data:
            return

        all_x = np.concatenate(self.x_data)
        all_y = np.concatenate(self.y_data)

        param_axis_data = all_y if self.vertical else all_x
        value_axis_data = all_x if self.vertical else all_y

        low, high = min(param_start, param_end), max(param_start, param_end)
        mask = (param_axis_data >= low) & (param_axis_data <= high)

        plot_kwargs = {"marker": ".", "linestyle": "", "color": color}
        plot_kwargs["alpha"] = kwargs.pop("alpha", self.alpha)
        plot_kwargs["markersize"] = kwargs.pop("markersize", self.markersize)
        plot_kwargs["rasterized"] = True
        plot_kwargs.update(kwargs)

        if self.vertical:
            x_to_color = value_axis_data[mask]
            y_to_color = param_axis_data[mask]
        else:
            x_to_color = param_axis_data[mask]
            y_to_color = value_axis_data[mask]

        self.ax_plot.plot(x_to_color, y_to_color, **plot_kwargs)
        if label:
            self.ax_plot.plot([], [], linestyle="-", color=color, label=label)


def plot_classified_transitions(
    diagram: BifurcationDiagram,
    transitions: List[Tuple[DynamicsState, float, object]],
    labels: Optional[Dict[DynamicsState, str]] = None,
    colors: Optional[Dict[DynamicsState, str]] = None,
    verbose: bool = True,
) -> None:
    """Overlay classified state intervals and transition markers on a ``BifurcationDiagram``."""
    label_map = labels or STATE_LABELS_EN
    color_map = colors or STATE_COLORS
    used_labels = set()

    for idx in range(len(transitions) - 1):
        state, start_para, info = transitions[idx]
        _, end_para, _ = transitions[idx + 1]

        base_label = label_map.get(state)
        legend_label = None if base_label in used_labels else base_label
        if legend_label:
            used_labels.add(legend_label)

        color = color_map.get(state, "#999999")
        diagram.color_range(start_para, end_para, color, label=legend_label)

        if state in {DynamicsState.CASCADE, DynamicsState.CRISIS}:
            diagram.add_marker(start_para, label=None, color=color)

        if verbose:
            detail = ""
            if state in {DynamicsState.PERIODIC, DynamicsState.CASCADE}:
                detail = f" (period={info})"
            elif state == DynamicsState.INTERMITTENCY and info is not None:
                detail = f" (mean_laminar={info:.1f})"
            elif state == DynamicsState.CRISIS and info is not None:
                detail = f" (expansion={info:.2f}x)"
            elif state == DynamicsState.CHAOS and info is not None:
                detail = f" (K={info:.2f})"
            print(f"[{idx + 1}] {base_label} at P={start_para:.8f}{detail}")


class VideoRenderer:
    """Context manager for saving Matplotlib figures frame-by-frame via FFmpeg."""

    def __init__(
        self,
        fig,
        title: str,
        filename: str | Path,
        fps: int = 30,
        dpi: int = 150,
    ):
        self.fig = fig
        self.filepath = Path(filename)
        self.fps = fps
        self.dpi = dpi

        metadata = {"title": title, "artist": "Matplotlib"}
        self.writer = FFMpegWriter(fps=self.fps, metadata=metadata)
        self.saving_context = None

    def __enter__(self) -> VideoRenderer:
        if self.filepath.parent and str(self.filepath.parent) != ".":
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.saving_context = self.writer.saving(self.fig, str(self.filepath), dpi=self.dpi)
        self.saving_context.__enter__()
        return self

    def grab_frame(self) -> None:
        self.writer.grab_frame()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.saving_context:
            self.saving_context.__exit__(exc_type, exc_val, exc_tb)


class Plotter:
    """Simple 1D line/scatter plot helper."""

    def __init__(
        self,
        title: str,
        xlabel: str,
        ylabel: str = r"$\theta$",
        ax=None,
        color: str = "blue",
        alpha: float = 1.0,
        linestyle: str = "-",
        marker: str = ".",
        markersize: float = 4.0,
        lw: float = 1.0,
        figsize: Tuple[float, float] = (12, 4),
    ):
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel

        if ax is None:
            self.fig, self.ax_plot = plt.subplots(figsize=figsize)
            self.is_embedded = False
        else:
            self.ax_plot = ax
            self.fig = ax.get_figure()
            self.is_embedded = True

        (self.line,) = self.ax_plot.plot(
            [],
            [],
            marker=marker,
            markersize=markersize,
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=lw,
        )

        self.ax_plot.set_title(self.title)
        self.ax_plot.set_xlabel(self.xlabel)
        self.ax_plot.set_ylabel(self.ylabel)
        if not self.is_embedded:
            self.fig.tight_layout()

    def draw(
        self,
        x: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        show: bool = True,
    ) -> None:
        """Update plotted data and optionally show the figure."""
        if y is None:
            raise ValueError("y must be provided.")
        if x is None:
            x = np.arange(len(y))

        self.line.set_data(x, y)
        self.ax_plot.relim()
        self.ax_plot.autoscale_view()
        if show and not self.is_embedded:
            plt.show()
