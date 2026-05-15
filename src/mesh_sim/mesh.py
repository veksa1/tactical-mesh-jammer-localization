"""Time-varying connectivity graph between drone nodes (unit-disk model)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import networkx as nx


@dataclass
class MeshConfig:
    r_comm: float = 25.0   # unit-disk communication radius (m)
    link_loss: float = 0.1  # per-link packet drop probability
    hop_delay: int = 1      # integer tick delay per hop (>=0)


def build_unit_disk_graph(positions: np.ndarray, r_comm: float) -> nx.Graph:
    """Edges between nodes within r_comm of each other.

    positions: (N,2) array of drone positions.
    """
    n = positions.shape[0]
    g = nx.Graph()
    g.add_nodes_from(range(n))
    # O(N^2) is fine at hackathon scale (N << 1e3).
    diffs = positions[:, None, :] - positions[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    iu, ju = np.where((dists < r_comm) & (np.triu(np.ones_like(dists, dtype=bool), k=1)))
    for i, j in zip(iu.tolist(), ju.tolist()):
        g.add_edge(i, j, weight=float(dists[i, j]))
    return g


def connected_component_of(g: nx.Graph, node: int) -> set[int]:
    return nx.node_connected_component(g, node)


def shortest_path_tree_to(g: nx.Graph, sink: int) -> dict[int, list[int]]:
    """For every node reachable from `sink`, return its shortest path TO the sink.

    Path is a list of node ids ending in `sink`. The sink itself maps to [sink].
    """
    paths: dict[int, list[int]] = {}
    if sink not in g:
        return paths
    # nx.single_source_shortest_path gives paths FROM the sink to each node;
    # reverse them so they read drone -> ... -> sink for forwarding clarity.
    for dst, path in nx.single_source_shortest_path(g, sink).items():
        paths[dst] = list(reversed(path))
    return paths
