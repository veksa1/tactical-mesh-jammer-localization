"""Run the Phase 1 simulator with a live matplotlib view.

Example:
    python scripts/run_demo.py
    python scripts/run_demo.py --n-drones 16 --r-comm 22 --link-loss 0.2 --policy flooding
    python scripts/run_demo.py --headless --n-ticks 150
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly from a fresh clone without `pip install -e .`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mesh_sim.mesh import MeshConfig
from mesh_sim.network import ForwardPolicy
from mesh_sim.physics import RSSIModel
from mesh_sim.particle_filter import PFConfig
from mesh_sim.simulator import SimConfig, Simulator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tactical Mesh Jammer Localization — Phase 1 sim")
    p.add_argument("--n-drones", type=int, default=12)
    p.add_argument("--r-comm", type=float, default=25.0, help="mesh communication radius (m)")
    p.add_argument("--link-loss", type=float, default=0.1, help="per-link packet drop probability")
    p.add_argument("--hop-delay", type=int, default=1, help="per-hop integer tick delay")
    p.add_argument("--policy", choices=["flooding", "shortest_path"], default="shortest_path")
    p.add_argument("--n-ticks", type=int, default=200)
    p.add_argument("--n-particles", type=int, default=2000)
    p.add_argument("--sigma-db", type=float, default=3.0, help="RSSI measurement noise std (dB)")
    p.add_argument("--drone-speed", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--headless", action="store_true", help="run without matplotlib animation")
    p.add_argument("--save", type=str, default=None, help="save animation to file (e.g. demo.gif)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SimConfig(
        n_drones=args.n_drones,
        drone_speed=args.drone_speed,
        seed=args.seed,
        n_ticks=args.n_ticks,
        mesh=MeshConfig(r_comm=args.r_comm, link_loss=args.link_loss, hop_delay=args.hop_delay),
        rssi=RSSIModel(sigma_db=args.sigma_db),
        pf=PFConfig(n_particles=args.n_particles),
        policy=ForwardPolicy(args.policy),
    )
    sim = Simulator(cfg)

    if args.headless:
        import numpy as np
        last_err = float("nan")
        for _ in range(args.n_ticks):
            st = sim.step()
            last_err = float(np.linalg.norm(st.pf_mean - st.jammer_xy))
        print(f"final tick={sim.tick - 1}  |err|={last_err:.2f} m  "
              f"delivered_total={sim.network.delivered_count()}")
        return

    # Lazy-import matplotlib so --headless works on machines without a display backend.
    from mesh_sim.viz import LiveViz
    viz = LiveViz(sim)
    viz.run(n_ticks=args.n_ticks, save_path=args.save)


if __name__ == "__main__":
    main()
