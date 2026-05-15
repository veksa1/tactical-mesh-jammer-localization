"""Bootstrap particle filter for static / slow-moving 2D emitter localization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .physics import RSSIModel


@dataclass
class PFConfig:
    n_particles: int = 2000
    process_std: float = 0.5      # m, random-walk on emitter pose between ticks
    jitter_std: float = 0.3       # m, regularization noise after resampling
    ess_resample_frac: float = 0.5  # resample when ESS / N falls below this


class ParticleFilter:
    """Bootstrap PF over 2D emitter position. State = (x, y)."""

    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        rssi_model: RSSIModel,
        cfg: PFConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.bounds = bounds  # (xmin, xmax, ymin, ymax)
        self.rssi_model = rssi_model
        self.cfg = cfg or PFConfig()
        self.rng = rng or np.random.default_rng()

        xmin, xmax, ymin, ymax = bounds
        n = self.cfg.n_particles
        self.particles = np.column_stack([
            self.rng.uniform(xmin, xmax, n),
            self.rng.uniform(ymin, ymax, n),
        ])
        self.log_w = np.full(n, -np.log(n))

    # ---- core PF steps -------------------------------------------------

    def predict(self) -> None:
        """Random-walk dynamics; cheap prior on slowly drifting emitter."""
        self.particles += self.rng.normal(
            0.0, self.cfg.process_std, size=self.particles.shape
        )
        self._clip_to_bounds()

    def update(self, observations: list[tuple[np.ndarray, float]]) -> None:
        """observations = list of (sensor_xy, rssi_dbm) tuples that arrived at sink."""
        if not observations:
            return
        for sensor_xy, rssi in observations:
            d = np.linalg.norm(self.particles - sensor_xy[None, :], axis=1)
            self.log_w += self.rssi_model.log_likelihood(rssi, d)

        # Normalize in log-space for numerical stability.
        self.log_w -= np.max(self.log_w)
        w = np.exp(self.log_w)
        w_sum = w.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            # all-zero likelihood: re-diffuse rather than crash
            self.log_w = np.full_like(self.log_w, -np.log(len(self.log_w)))
            return
        w /= w_sum
        self.log_w = np.log(w + 1e-300)

        if self._ess(w) < self.cfg.ess_resample_frac * len(w):
            self._resample(w)

    # ---- diagnostics ---------------------------------------------------

    def weights(self) -> np.ndarray:
        w = np.exp(self.log_w - np.max(self.log_w))
        return w / w.sum()

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        """Weighted mean and 2x2 covariance of the particle cloud."""
        w = self.weights()
        mean = (w[:, None] * self.particles).sum(axis=0)
        diff = self.particles - mean
        cov = (w[:, None, None] * (diff[:, :, None] * diff[:, None, :])).sum(axis=0)
        return mean, cov

    # ---- helpers -------------------------------------------------------

    def _ess(self, w: np.ndarray) -> float:
        return 1.0 / np.sum(w * w)

    def _resample(self, w: np.ndarray) -> None:
        """Systematic resampling + small regularization jitter."""
        n = len(w)
        positions = (self.rng.uniform(0, 1) + np.arange(n)) / n
        cumw = np.cumsum(w)
        cumw[-1] = 1.0  # guard against fp drift
        idx = np.searchsorted(cumw, positions)
        self.particles = self.particles[idx]
        self.particles += self.rng.normal(0.0, self.cfg.jitter_std, size=self.particles.shape)
        self._clip_to_bounds()
        self.log_w = np.full(n, -np.log(n))

    def _clip_to_bounds(self) -> None:
        xmin, xmax, ymin, ymax = self.bounds
        np.clip(self.particles[:, 0], xmin, xmax, out=self.particles[:, 0])
        np.clip(self.particles[:, 1], ymin, ymax, out=self.particles[:, 1])
