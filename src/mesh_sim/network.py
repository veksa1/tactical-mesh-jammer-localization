"""Minimal mesh networking: flooding (with dup suppression) and BFS/shortest-path routing.

Each message is a small, timestamped observation report. Per-link loss and a
per-hop integer delay model the realities of a noisy, partially connected mesh.
The sink is the only node that runs the fusion (estimator) step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
from typing import Iterable
import numpy as np
import networkx as nx

from .mesh import shortest_path_tree_to


class ForwardPolicy(str, Enum):
    FLOODING = "flooding"
    SHORTEST_PATH = "shortest_path"


@dataclass(frozen=True)
class Observation:
    """ObsV1-ish telemetry: who, when, where, what was measured."""
    drone_id: int
    tick: int
    sensor_xy: tuple[float, float]
    rssi_dbm: float

    def key(self) -> tuple[int, int]:
        return (self.drone_id, self.tick)


@dataclass
class _Packet:
    obs: Observation
    arrive_tick: int  # tick at which this packet becomes available at `at_node`
    at_node: int
    visited: frozenset[int] = field(default_factory=frozenset)


class Network:
    """Discrete-time mesh transport with per-link loss and per-hop delay."""

    def __init__(
        self,
        sink: int,
        policy: ForwardPolicy = ForwardPolicy.SHORTEST_PATH,
        link_loss: float = 0.1,
        hop_delay: int = 1,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.sink = sink
        self.policy = policy
        self.link_loss = float(link_loss)
        self.hop_delay = int(hop_delay)
        self.rng = rng or np.random.default_rng()

        # Packets in flight, bucketed by tick they become available at `at_node`.
        self._in_flight: dict[int, list[_Packet]] = defaultdict(list)
        # Seen (drone_id, tick) keys per node — used to suppress flooding loops.
        self._seen_at: dict[int, set[tuple[int, int]]] = defaultdict(set)
        # Sink-delivered keys, to avoid double-counting an obs that arrived via multiple paths.
        self._delivered_keys: set[tuple[int, int]] = set()

    # ---- public API ----------------------------------------------------

    def inject(self, obs: Observation, tick: int) -> None:
        """A drone produces an observation and pushes it onto its own queue."""
        pkt = _Packet(obs=obs, arrive_tick=tick, at_node=obs.drone_id, visited=frozenset())
        self._in_flight[tick].append(pkt)

    def step(self, tick: int, graph: nx.Graph) -> list[Observation]:
        """Advance the network by one tick. Returns observations newly delivered to the sink."""
        delivered: list[Observation] = []
        ready = self._in_flight.pop(tick, [])

        # Precompute routes once per tick if we're routing.
        next_hop: dict[int, int] = {}
        if self.policy is ForwardPolicy.SHORTEST_PATH:
            paths = shortest_path_tree_to(graph, self.sink)
            for src, path in paths.items():
                if len(path) >= 2:
                    next_hop[src] = path[1]  # one step toward the sink

        for pkt in ready:
            key = pkt.obs.key()

            # Duplicate suppression: drop if we've already handled this obs at this node.
            seen = self._seen_at[pkt.at_node]
            if key in seen:
                continue
            seen.add(key)

            # Delivery at sink.
            if pkt.at_node == self.sink:
                if key not in self._delivered_keys:
                    self._delivered_keys.add(key)
                    delivered.append(pkt.obs)
                continue

            # Forward.
            neighbors = list(graph.neighbors(pkt.at_node)) if pkt.at_node in graph else []
            if not neighbors:
                continue  # partitioned; packet sits dead

            if self.policy is ForwardPolicy.FLOODING:
                targets = [n for n in neighbors if n not in pkt.visited]
            else:
                nh = next_hop.get(pkt.at_node)
                targets = [nh] if nh is not None else []

            new_visited = pkt.visited | {pkt.at_node}
            for nb in targets:
                if self.rng.random() < self.link_loss:
                    continue  # link dropped this hop
                fwd = _Packet(
                    obs=pkt.obs,
                    arrive_tick=tick + max(self.hop_delay, 1),
                    at_node=nb,
                    visited=new_visited,
                )
                self._in_flight[fwd.arrive_tick].append(fwd)

        return delivered

    # ---- diagnostics ---------------------------------------------------

    def pending_count(self) -> int:
        return sum(len(v) for v in self._in_flight.values())

    def delivered_count(self) -> int:
        return len(self._delivered_keys)
