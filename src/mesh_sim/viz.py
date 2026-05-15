"""Matplotlib visualization for the live sim."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import networkx as nx

from .simulator import Simulator, SimState


def _cov_ellipse(mean: np.ndarray, cov: np.ndarray, n_std: float = 2.0) -> Ellipse:
    """Return an Ellipse patch representing the n_std covariance contour."""
    if not np.all(np.isfinite(cov)):
        return Ellipse(xy=mean, width=0.0, height=0.0)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0.0, None)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    return Ellipse(xy=mean, width=width, height=height, angle=angle)


class LiveViz:
    def __init__(self, sim: Simulator) -> None:
        self.sim = sim
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        xmin, xmax, ymin, ymax = sim.cfg.bounds
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)
        self.ax.set_aspect("equal")
        self.ax.set_title("Tactical Mesh Jammer Localization — Phase 1 sim")

        self.particle_scatter = self.ax.scatter([], [], s=2, c="#1f77b4", alpha=0.15, label="particles")
        self.drone_scatter = self.ax.scatter([], [], s=60, c="#2ca02c", marker="^", label="drones", zorder=3)
        self.sink_scatter = self.ax.scatter([], [], s=120, c="#ff7f0e", marker="*", label="sink", zorder=4)
        self.jammer_scatter = self.ax.scatter([], [], s=140, c="#d62728", marker="X", label="jammer (GT)", zorder=5)
        self.mean_scatter = self.ax.scatter([], [], s=80, c="#9467bd", marker="o", label="PF mean", zorder=4)

        self._edge_lines: list = []
        self._ellipse = None
        self._status_text = self.ax.text(
            0.02, 0.98, "", transform=self.ax.transAxes,
            ha="left", va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )
        self.ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    def update(self, state: SimState) -> None:
        sink = self.sim.cfg.sink_id

        self.particle_scatter.set_offsets(state.particles)
        self.drone_scatter.set_offsets(state.drone_xy)
        self.sink_scatter.set_offsets(state.drone_xy[sink:sink + 1])
        self.jammer_scatter.set_offsets(state.jammer_xy[None, :])
        self.mean_scatter.set_offsets(state.pf_mean[None, :])

        for ln in self._edge_lines:
            ln.remove()
        self._edge_lines.clear()
        sink_component = (
            nx.node_connected_component(state.graph, sink) if sink in state.graph else set()
        )
        for u, v in state.graph.edges():
            in_sink_cc = u in sink_component and v in sink_component
            color = "#444" if in_sink_cc else "#bbb"
            alpha = 0.7 if in_sink_cc else 0.3
            ln, = self.ax.plot(
                [state.drone_xy[u, 0], state.drone_xy[v, 0]],
                [state.drone_xy[u, 1], state.drone_xy[v, 1]],
                "-", lw=0.8, color=color, alpha=alpha, zorder=1,
            )
            self._edge_lines.append(ln)

        if self._ellipse is not None:
            self._ellipse.remove()
        ell = _cov_ellipse(state.pf_mean, state.pf_cov, n_std=2.0)
        ell.set_edgecolor("#9467bd")
        ell.set_facecolor("none")
        ell.set_lw(1.5)
        self.ax.add_patch(ell)
        self._ellipse = ell

        err = float(np.linalg.norm(state.pf_mean - state.jammer_xy))
        self._status_text.set_text(
            f"tick={state.tick}  "
            f"delivered_now={len(state.delivered_this_tick)}  "
            f"sink_cc={len(sink_component)}/{self.sim.cfg.n_drones}  "
            f"|err|={err:5.2f} m"
        )

    def run(self, n_ticks: int, interval_ms: int = 80, save_path: str | None = None) -> None:
        from matplotlib.animation import FuncAnimation

        def _frame(_):
            state = self.sim.step()
            self.update(state)
            return ()

        anim = FuncAnimation(self.fig, _frame, frames=n_ticks, interval=interval_ms, blit=False, repeat=False)
        if save_path:
            anim.save(save_path, fps=max(1, int(1000 / interval_ms)))
        else:
            plt.show()
