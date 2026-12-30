"""Interactive Matplotlib GUI for exploring circle-map cobweb diagrams and trajectories."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider, TextBox

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chaos_route_classifier.pipeline import CircleMap, circle_map, circle_map_lift


def launch_cobweb_explorer() -> None:
    """Open an interactive cobweb and time-series visualization for the circle map."""
    state = {
        "use_lift": False,
        "map_type": CircleMap.M1,
    }

    fig, (ax_cobweb, ax_timeseries) = plt.subplots(
        2, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1.5]}
    )
    plt.subplots_adjust(left=0.1, bottom=0.35, right=0.95, top=0.95, hspace=0.3)

    (line_diag,) = ax_cobweb.plot([0, 2 * np.pi], [0, 2 * np.pi], "k--", alpha=0.5, label="y = x")
    (line_f,) = ax_cobweb.plot([], [], "b-", lw=2, label=r"$M(\theta_n; \Omega, K)$")
    (line_cobweb,) = ax_cobweb.plot([], [], "r-", lw=1.5, alpha=0.8, label="Cobweb path")
    (point_start,) = ax_cobweb.plot([], [], "go", markersize=8, label=r"Start $\theta_0$")

    ax_cobweb.set_xlabel(r"$\theta_n$")
    ax_cobweb.set_ylabel(r"$\theta_{n+1}$")
    ax_cobweb.grid(True, alpha=0.3)
    ax_cobweb.legend(loc="upper left")

    (line_timeseries,) = ax_timeseries.plot([], [], ".-", color="red", label="Time series")
    ax_timeseries.set_xlabel("Iteration n")
    ax_timeseries.set_ylabel(r"$\theta_n$")
    ax_timeseries.grid(True, alpha=0.3)
    ax_timeseries.set_title("Trajectory Time Evolution")

    # Controls
    slider_omega = Slider(plt.axes([0.15, 0.22, 0.65, 0.03]), r"$\Omega$", 0.0, 1.0, valinit=0.5, valstep=0.001)
    slider_k = Slider(plt.axes([0.15, 0.16, 0.65, 0.03]), r"$K$", 0.0, 10.0, valinit=1.91, valstep=0.01)
    slider_theta0 = Slider(plt.axes([0.15, 0.10, 0.65, 0.03]), r"$\theta_0$", 0.0, 1.0, valinit=0.35, valstep=0.01)

    txt_iters = TextBox(plt.axes([0.15, 0.04, 0.12, 0.04]), "Steps: ", initial="100")
    btn_map = Button(plt.axes([0.29, 0.04, 0.14, 0.04]), "Map: M1")
    btn_mode = Button(plt.axes([0.45, 0.04, 0.18, 0.04]), "Mode: Mod 1")
    btn_save = Button(plt.axes([0.65, 0.04, 0.15, 0.04]), "Save PDFs")

    def update(_val=None) -> None:
        omega = slider_omega.val
        k = slider_k.val
        theta0 = slider_theta0.val
        use_lift = state["use_lift"]
        map_type = state["map_type"]

        try:
            iters = max(1, int(txt_iters.text))
        except ValueError:
            iters = 50

        domain_max = 1.0 if map_type == CircleMap.M1 else 2.0 * np.pi
        jump_threshold = 0.5 * domain_max
        func = circle_map_lift(map_type) if use_lift else circle_map(map_type)

        px, py = [theta0], [0.0]
        trajectory_vals = [theta0]
        t_current = theta0

        for _ in range(iters):
            t_next = float(func(t_current, omega, k))
            px.append(t_current)
            py.append(t_next)

            if not use_lift and abs(t_next - t_current) > jump_threshold:
                px.append(np.nan)
                py.append(np.nan)

            px.append(t_next)
            py.append(t_next)
            t_current = t_next
            trajectory_vals.append(t_current)

        line_cobweb.set_data(px, py)
        point_start.set_data([theta0], [0.0])

        if use_lift:
            max_val = max(float(np.nanmax(px)), float(np.nanmax(py)), domain_max) + domain_max * 0.1
            t_vals = np.linspace(0, max_val, 2000)
            line_f.set_data(t_vals, func(t_vals, omega, k))
            line_f.set_label(r"$M(\theta_n; \Omega, K)$ (Lift)")
            ax_cobweb.set_xlim(0, max_val)
            ax_cobweb.set_ylim(0, max_val)
            line_diag.set_data([0, max_val], [0, max_val])
            ax_cobweb.set_title(rf"Cobweb Diagram (Lift): $\Omega={omega:.3f}, K={k:.2f}, \theta_0={theta0:.2f}$")
        else:
            t_vals = np.linspace(0, domain_max, 2000)
            y_vals = func(t_vals, omega, k)
            y_plot = np.copy(y_vals)
            y_plot[:-1][np.abs(np.diff(y_vals)) > jump_threshold] = np.nan

            line_f.set_data(t_vals, y_plot)
            line_f.set_label(r"$M(\theta_n; \Omega, K)$")
            ax_cobweb.set_xlim(0, domain_max)
            ax_cobweb.set_ylim(0, domain_max)
            line_diag.set_data([0, domain_max], [0, domain_max])
            ax_cobweb.set_title(rf"Cobweb Diagram: $\Omega={omega:.3f}, K={k:.2f}, \theta_0={theta0:.2f}$")

        line_timeseries.set_data(np.arange(iters + 1), trajectory_vals)
        ax_timeseries.set_xlim(0, iters)
        ax_timeseries.relim()
        ax_timeseries.autoscale_view(scalex=False, scaley=True)

        ax_cobweb.legend(loc="upper left")
        fig.canvas.draw_idle()

    def toggle_map(_event) -> None:
        if state["map_type"] == CircleMap.M1:
            state["map_type"] = CircleMap.M2
            btn_map.label.set_text("Map: M2")
            slider_theta0.valmax = 2.0 * np.pi
            slider_theta0.ax.set_xlim(0, 2.0 * np.pi)
        else:
            state["map_type"] = CircleMap.M1
            btn_map.label.set_text("Map: M1")
            if slider_theta0.val > 1.0:
                slider_theta0.set_val(1.0)
            slider_theta0.valmax = 1.0
            slider_theta0.ax.set_xlim(0, 1.0)

        if not state["use_lift"]:
            mod_label = "1" if state["map_type"] == CircleMap.M1 else "2pi"
            btn_mode.label.set_text(f"Mode: Mod {mod_label}")
        update()

    def toggle_mode(_event) -> None:
        state["use_lift"] = not state["use_lift"]
        mod_label = "1" if state["map_type"] == CircleMap.M1 else "2pi"
        btn_mode.label.set_text("Mode: Lift" if state["use_lift"] else f"Mode: Mod {mod_label}")
        update()

    def save_images(_event) -> None:
        mode_str = "Lift" if state["use_lift"] else "Mod"

        fig_c, ax_c = plt.subplots(figsize=(5, 5))
        ax_c.plot(*line_diag.get_data(), "k--", alpha=0.5, label="y = x")
        ax_c.plot(*line_f.get_data(), "b-", lw=2, label=line_f.get_label())
        ax_c.plot(*line_cobweb.get_data(), "r-", lw=1.5, alpha=0.8, label="Cobweb path")
        ax_c.plot(*point_start.get_data(), "go", markersize=8, label=r"Start $\theta_0$")
        ax_c.set_xlim(ax_cobweb.get_xlim())
        ax_c.set_ylim(ax_cobweb.get_ylim())
        ax_c.set_xlabel(r"$\theta_n$")
        ax_c.set_ylabel(r"$\theta_{n+1}$")
        ax_c.grid(True, alpha=0.3)
        ax_c.legend(loc="upper left")
        cobweb_file = f"cobweb_{mode_str}.pdf"
        fig_c.savefig(cobweb_file, bbox_inches="tight", dpi=300)
        plt.close(fig_c)

        fig_t, ax_t = plt.subplots(figsize=(8, 5))
        ax_t.plot(*line_timeseries.get_data(), ".-", color="red")
        ax_t.set_xlim(ax_timeseries.get_xlim())
        ax_t.set_ylim(ax_timeseries.get_ylim())
        ax_t.set_xlabel("n")
        ax_t.set_ylabel(r"$\theta_n$")
        ax_t.grid(True, alpha=0.3)
        ts_file = f"timeseries_{mode_str}.pdf"
        fig_t.savefig(ts_file, bbox_inches="tight", dpi=300)
        plt.close(fig_t)
        print(f"Saved {cobweb_file} and {ts_file}")

    slider_omega.on_changed(update)
    slider_k.on_changed(update)
    slider_theta0.on_changed(update)
    txt_iters.on_submit(update)
    btn_map.on_clicked(toggle_map)
    btn_mode.on_clicked(toggle_mode)
    btn_save.on_clicked(save_images)

    update()
    plt.show()


if __name__ == "__main__":
    launch_cobweb_explorer()
