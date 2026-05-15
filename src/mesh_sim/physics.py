"""Log-distance RSSI propagation with Gaussian measurement noise (in dB)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RSSIModel:
    p_tx_dbm: float = 20.0      # emitter EIRP at d0
    d0: float = 1.0             # reference distance (m)
    path_loss_exp: float = 2.6  # n in log-distance model
    sigma_db: float = 3.0       # shadowing / measurement noise (dB)
    rssi_floor_db: float = -110.0  # receiver sensitivity floor

    def expected_rssi(self, dist: np.ndarray | float) -> np.ndarray:
        """Mean RSSI in dBm at distance d from the emitter (vectorized)."""
        d = np.maximum(np.asarray(dist, dtype=float), 1e-3)
        rssi = self.p_tx_dbm - 10.0 * self.path_loss_exp * np.log10(d / self.d0)
        return rssi

    def sample(self, dist: np.ndarray | float, rng: np.random.Generator) -> np.ndarray:
        """Sample noisy RSSI in dBm; clipped at the receiver floor."""
        mean = self.expected_rssi(dist)
        noisy = mean + rng.normal(0.0, self.sigma_db, size=np.shape(mean))
        return np.maximum(noisy, self.rssi_floor_db)

    def log_likelihood(self, rssi_obs: float, dist: np.ndarray) -> np.ndarray:
        """log p(rssi_obs | dist) under a Gaussian RSSI model (vector over particles)."""
        mu = self.expected_rssi(dist)
        z = (rssi_obs - mu) / self.sigma_db
        # drop constant -0.5*log(2*pi*sigma^2) since we normalize weights anyway
        return -0.5 * z * z
