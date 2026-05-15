"""Discrete-time simulator: drones move, sense, transmit; sink runs the PF."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import networkx as nx

from .physics import RSSIModel
from .particle_filter import ParticleFilter, PFConfig
from .mesh import MeshConfig, build_unit_disk_graph
from .network import Network, Observation, ForwardPolicy


@dataclass
class SimConfig:
    n_drones: int = 12
    bounds: tuple[float, float, float, float] = (0.0, 100.0, 0.0, 100.0)
    drone_speed: float = 1.5      # m / tick, random-walk magnitude
    jammer_speed: float = 0.0     # static by default
    sink_id: int = 0
    seed: int = 0
    n_ticks: int = 200
    mesh: MeshConfig = field(default_factory=MeshConfig)
    rssi: RSSIModel = field(default_factory=RSSIModel)
    pf: PFConfig = field(default_factory=PFConfig)
    policy: ForwardPolicy = ForwardPolicy.SHORTEST_PATH


@dataclass
class SimState:
    tick: int
    drone_xy: np.ndarray
    jammer_xy: np.ndarray
    graph: nx.Graph
    delivered_this_tick: list[Observation]
    pf_mean: np.ndarray
    pf_cov: np.ndarray
    particles: np.ndarray


class Simulator:
    def __init__(self, cfg: SimConfig | None = None) -> None:
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        xmin, xmax, ymin, ymax = self.cfg.bounds

        self.drone_xy = np.column_stack([
            self.rng.uniform(xmin, xmax, self.cfg.n_drones),
            self.rng.uniform(ymin, ymax, self.cfg.n_drones),
        ])
        self.jammer_xy = np.array([
            self.rng.uniform(xmin + 0.2 * (xmax - xmin), xmax - 0.2 * (xmax - xmin)),
            self.rng.uniform(ymin + 0.2 * (ymax - ymin), ymax - 0.2 * (ymax - ymin)),
        ])

        self.pf = ParticleFilter(
            bounds=self.cfg.bounds,
            rssi_model=self.cfg.rssi,
            cfg=self.cfg.pf,
            rng=self.rng,
        )
        self.network = Network(
            sink=self.cfg.sink_id,
            policy=self.cfg.policy,
            link_loss=self.cfg.mesh.link_loss,
            hop_delay=self.cfg.mesh.hop_delay,
            rng=self.rng,
        )
        self.tick = 0

    # ---- main loop -----------------------------------------------------

    def step(self) -> SimState:
        # 1. World update: drones random-walk, jammer optionally drifts.
        self._move_entities()

        # 2. Topology recompute.
        graph = build_unit_disk_graph(self.drone_xy, self.cfg.mesh.r_comm)

        # 3. Each drone samples RSSI and injects an observation.
        for i in range(self.cfg.n_drones):
            d = float(np.linalg.norm(self.drone_xy[i] - self.jammer_xy))
            rssi = float(self.cfg.rssi.sample(d, self.rng))
            obs = Observation(
                drone_id=i,
                tick=self.tick,
                sensor_xy=(float(self.drone_xy[i, 0]), float(self.drone_xy[i, 1])),
                rssi_dbm=rssi,
            )
            self.network.inject(obs, self.tick)

        # 4. Advance network one tick; only what reaches the sink updates the PF.
        delivered = self.network.step(self.tick, graph)

        # 5. PF predict + batch update at sink.
        self.pf.predict()
        if delivered:
            obs_for_pf = [
                (np.asarray(o.sensor_xy, dtype=float), o.rssi_dbm) for o in delivered
            ]
            self.pf.update(obs_for_pf)

        mean, cov = self.pf.estimate()
        state = SimState(
            tick=self.tick,
            drone_xy=self.drone_xy.copy(),
            jammer_xy=self.jammer_xy.copy(),
            graph=graph,
            delivered_this_tick=delivered,
            pf_mean=mean,
            pf_cov=cov,
            particles=self.pf.particles.copy(),
        )
        self.tick += 1
        return state

    # ---- helpers -------------------------------------------------------

    def _move_entities(self) -> None:
        xmin, xmax, ymin, ymax = self.cfg.bounds
        if self.cfg.drone_speed > 0:
            self.drone_xy += self.rng.normal(0.0, self.cfg.drone_speed, size=self.drone_xy.shape)
            np.clip(self.drone_xy[:, 0], xmin, xmax, out=self.drone_xy[:, 0])
            np.clip(self.drone_xy[:, 1], ymin, ymax, out=self.drone_xy[:, 1])
        if self.cfg.jammer_speed > 0:
            self.jammer_xy += self.rng.normal(0.0, self.cfg.jammer_speed, size=2)
            self.jammer_xy[0] = np.clip(self.jammer_xy[0], xmin, xmax)
            self.jammer_xy[1] = np.clip(self.jammer_xy[1], ymin, ymax)
