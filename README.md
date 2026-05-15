# Tactical Mesh Jammer Localization

> Swarm-style cooperative RF emitter localization over a partially connected mesh — sim-first, with a path to packet-capable Wi‑Fi adapters.

A small fleet of drones cooperatively localize a jammer / RF emitter on a 2D map. Each drone measures received signal strength (RSSI), wraps it into a timestamped telemetry message, and forwards it over a noisy, partially connected mesh to a designated sink. The sink runs a bootstrap particle filter and reports a posterior (mean + uncertainty ellipse) on the emitter's location.

Phase 1 is **purely simulated** — physics, mesh, networking, fusion, and visualization — designed to make the underlying algorithm legible and tunable before adding real radios.

## Phase 1 scope

- **Physics** — log-distance RSSI field, additive Gaussian noise in dB, receiver floor.
- **Estimator** — bootstrap particle filter: predict (random-walk prior) → log-likelihood weighting from multi-node RSSI → systematic resampling with regularization jitter, ESS-triggered.
- **Mesh (mandatory)** — drones are *not* assumed fully connected. The connectivity graph is rebuilt every tick from a unit-disk model (`r_comm`) as drones move. Partitions, sparse topologies, and isolated nodes are the normal case.
- **Networking** — discrete-time ticks; small observation reports; per-link packet loss; per-hop integer delay; duplicate suppression; two forwarding policies:
  - `flooding` with visited-set duplicate suppression
  - `shortest_path` (BFS to sink, recomputed each tick as topology changes)
- **Fusion at sink** — only observations that successfully arrive at the sink update the particle filter (Option A: batch update per tick).

## Architecture

```mermaid
flowchart LR
    subgraph WORLD["World"]
        J((Jammer<br/>ground truth))
    end
    subgraph SWARM["Drone swarm (partially connected mesh)"]
        D1[Drone 1]
        D2[Drone 2]
        D3[Drone 3]
        Dn[Drone N]
        D1 <-->|RSSI obs| D2
        D2 <-->|RSSI obs| D3
        D1 -. partition .- Dn
    end
    subgraph SINK["Sink node"]
        NET[Mesh router<br/>flooding / BFS]
        PF[Particle filter<br/>predict → weight → resample]
        EST[(posterior:<br/>mean + uncertainty ellipse)]
        NET --> PF --> EST
    end
    J -. RF .-> D1
    J -. RF .-> D2
    J -. RF .-> D3
    J -. RF .-> Dn
    D1 --> NET
    D2 --> NET
    D3 --> NET
    Dn -. lossy / delayed / dropped .-> NET
```

Per simulator tick:

```
move drones / jammer
  → rebuild unit-disk graph
    → each drone samples RSSI and injects an obs packet
      → network advances one tick (loss + delay + policy)
        → sink collects delivered obs
          → PF predict + batch update
            → visualization frame
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Live animated demo
python scripts/run_demo.py

# Headless smoke test (no display required)
python scripts/run_demo.py --headless --n-ticks 150

# Stress the mesh: sparse comms + lossy links + flooding
python scripts/run_demo.py --r-comm 18 --link-loss 0.3 --policy flooding

# Save a gif for the README
python scripts/run_demo.py --save demo.gif --n-ticks 200
```

In the live view: drones (green ^), the sink (orange ★), the jammer ground truth (red ✕), the particle cloud (blue dots), the PF mean (purple ●) and 2σ uncertainty ellipse. Mesh edges inside the sink's connected component are drawn darker than edges outside it, so partitions are visible at a glance.

## Knobs

| Flag | Meaning | Default |
| --- | --- | --- |
| `--n-drones` | Number of drones (`N`) | 12 |
| `--r-comm` | Unit-disk comm radius (m) — drives connectivity sparsity | 25 |
| `--link-loss` | Per-link packet drop probability | 0.1 |
| `--hop-delay` | Integer tick delay per hop | 1 |
| `--policy` | `flooding` or `shortest_path` | `shortest_path` |
| `--sigma-db` | RSSI measurement noise std (dB) | 3.0 |
| `--n-particles` | Particle count | 2000 |
| `--drone-speed` | Random-walk step std per tick (m) | 1.5 |
| `--n-ticks` | Simulation length | 200 |
| `--seed` | RNG seed for reproducibility | 0 |
| `--headless` | Skip the animation | off |
| `--save` | Save animation to file (`.gif` / `.mp4`) | — |

## Assumptions & limitations

- **RSSI is ambiguous.** Equal-distance contours are circles; with too few well-spread sensors the posterior is multimodal, and the PF mean is a poor summary. The 2σ ellipse usually tells the truth.
- **Log-distance + Gaussian shadowing** is the bare minimum propagation model. Real environments add multipath, fast fading, antenna patterns, and obstacles — none of which are modeled.
- **Static path-loss exponent and `P_tx`.** In practice both are nuisance parameters; the sim treats them as known. Calibrating them online is future work.
- **Sink fusion only.** The estimator runs at one node. Distributed / consensus fusion is out of scope for Phase 1.
- **Batch updates per tick.** Out-of-order and asynchronous updates are listed under future hooks.
- **No security model.** Spoofed RSSI reports, Sybil nodes, byzantine forwarders — not addressed.

## Future hooks (TODO)

- **ObsV1 telemetry schema** — versioned, quantized (e.g. RSSI as int8 dBm offsets), with a stable wire format. The `Observation` dataclass in `network.py` is the seed.
- **TDOA / phase features** — additional likelihood terms when timing-capable adapters land. PF likelihood is already additive in log-space, so extra factors plug in cleanly.
- **Async / out-of-order updates** — convert the batch update into a per-message timestamped likelihood (handle late arrivals by reweighting against the particle snapshot at obs.tick).
- **Degraded mode** — gracefully fall back to RSSI-only when TDOA / phase are unavailable per-link.
- **Bridge to real adapters** — driver layer that exposes the same `Observation` stream from packet-capable Wi‑Fi adapters / Kova toolchain, so the sim and the live system share the fusion code.
- **Distributed fusion** — gossip-based particle / Gaussian-summary exchange when no single sink is reachable.

## Layout

```
src/mesh_sim/
  physics.py          # log-distance RSSI + Gaussian noise + log-likelihood
  particle_filter.py  # bootstrap PF (predict / weight / resample + jitter)
  mesh.py             # unit-disk graph, components, BFS shortest paths
  network.py          # discrete-time mesh transport, two forwarding policies
  simulator.py        # tick loop: move → topology → sense → transport → fuse
  viz.py              # matplotlib live view
scripts/
  run_demo.py         # CLI entrypoint
```
