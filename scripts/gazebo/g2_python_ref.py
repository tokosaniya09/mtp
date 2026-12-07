"""G2 Python reference (docs/gazebo_plan.md, G2) [Eng]: the 'always' method (full visibility, exact camera, base
observer, paper controller) for the scenario-A leader that G2 flies in Gazebo, plus the outer-loop rate check.

    .\\.venv\\Scripts\\python.exe scripts\\gazebo\\g2_python_ref.py --follower 2 [--seed 100] [--outer-hz 50]

Same setup as `run_phase2.py --scenario A --methods always --seed <seed>` (built with its own functions): start in
formation, level, zero relative velocity; T = 50 s, h = 1 ms. --outer-hz N: the outer policy (25) is evaluated only
every 1/N s and held in between (ZOH), as in the ROS node, which gets positions at 50 Hz; the observer and our
attitude loop still run every step. This isolates the effect of the outer-loop rate (plan §5 "Rates").
Writes results/gazebo/g2/python_ref/f<j>_s<seed>_<rate>.npz with t, e, v_ij, v_hat, mu, leader and follower positions.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase2 import build, follower_positions, make_parser, setup  # noqa: E402
from vsfc.config import load_case_study                               # noqa: E402
from vsfc.sim.phase2 import simulate_phase2                           # noqa: E402


class HeldOuter:
    """Outer policy evaluated every n calls (one call per simulation step) and held in between (ZOH)."""

    def __init__(self, outer, n: int):
        self.outer, self.n, self.k, self.mu = outer, int(n), 0, None

    def __call__(self, delta):
        if self.k % self.n == 0:
            self.mu = self.outer(delta)
        self.k += 1
        return self.mu


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--follower", type=int, default=2)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--outer-hz", type=float, default=0.0, help="0 = every step (1 kHz), as in all Python results")
    ap.add_argument("--T", type=float, default=50.0)
    a = ap.parse_args(argv)

    args = make_parser().parse_args(["--scenario", "A", "--follower", str(a.follower), "--seed", str(a.seed),
                                     "--methods", "always", "--T", str(a.T)])
    case = load_case_study()
    fol, scen, leader, system = setup(args, case)
    ctrl, est, uwb, vis, _ = build(args, "always", case, fol, scen)
    tag = "1000hz"
    if a.outer_hz > 0:
        n = int(round(1.0 / (a.outer_hz * args.h)))
        ctrl.outer = HeldOuter(ctrl.outer, n)
        tag = f"{a.outer_hz:g}hz"
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))      # start in formation, level (run_phase2)
    t0 = time.time()
    tr = simulate_phase2(system, ctrl, est, vis, uwb, x0, args.T, args.h)
    p_j = follower_positions(system, tr)
    p_i = np.array([leader.state(t)[0] for t in tr.t])
    out = ROOT / "results" / "gazebo" / "g2" / "python_ref"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"f{a.follower}_s{a.seed}_{tag}.npz", t=tr.t, e=tr.e, v_ij=tr.v_ij, v_hat=tr.v_hat, mu=tr.mu,
                        x_star=tr.x_star, p_leader=p_i, p_follower=p_j, h_i=system.h_i, delta=np.asarray(fol.delta),
                        mass=fol.mass)
    fe = tr.formation_error
    k = tr.t >= 5.0
    print(f"f{a.follower} {tag}: {time.time() - t0:.0f} s; formation error median {np.median(fe[k]):.4f} m, "
          f"max {fe[k].max():.4f} m (t >= 5 s), max over the run {fe.max():.4f} m; |mu| max "
          f"{np.linalg.norm(tr.mu, axis=1).max():.3f} N; leader-follower distance min "
          f"{np.linalg.norm(p_i - p_j, axis=1).min():.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
