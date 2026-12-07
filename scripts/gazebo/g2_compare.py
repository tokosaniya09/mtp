"""G2 comparison (docs/gazebo_plan.md, G2) [Eng]: Gazebo + PX4 run of the 'always' method vs the Python reference.

    .\\.venv\\Scripts\\python.exe scripts\\gazebo\\g2_compare.py [--seed 100]

Inputs: results/gazebo/g2/g2_seed<seed>.npz (ROS node g2_formation) and results/gazebo/g2/python_ref/f<j>_s<seed>_1000hz.npz
(scripts/gazebo/g2_python_ref.py). Both start in formation at t = 0 with the same leader (scenario A, seed).
Per follower: formation error ||x* e|| (true, m), velocity estimate error ||v_ij - v_hat|| (m/s), |mu| (N, paper units)
and its mean rate |d mu / dt| (N/s, smoothness, cf. D57), all over t >= 5 s; leader tracking error in Gazebo
(true - reference, m); control samples (s). Writes g2_seed<seed>_summary.md and g2_seed<seed>_check.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def stats(x):
    return float(np.median(x)), float(np.max(x)), float(np.sqrt(np.mean(np.square(x))))


def mu_rate(t, mu):
    dt = np.diff(t)
    ok = dt > 1e-6
    return float(np.mean(np.linalg.norm(np.diff(mu, axis=0)[ok], axis=1) / dt[ok]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--t0", type=float, default=5.0, help="metrics over t >= t0 (s)")
    ap.add_argument("--sub", default="", help="subfolder of results/gazebo/g2 with the Gazebo run (e.g. drag_off)")
    a = ap.parse_args(argv)
    d = ROOT / "results" / "gazebo" / "g2"
    gz = np.load(d / a.sub / f"g2_seed{a.seed}.npz", allow_pickle=False)
    t = gz["t"]
    new = gz["new"].astype(bool)
    k = (t >= a.t0) & new
    abort = str(gz["abort"])
    lines = [f"# G2 seed {a.seed}: Gazebo + PX4 SITL vs Python, 'always' method (exact sensing, paper controller)", "",
             f"Gazebo run: {t[0]:.2f} to {t[-1]:.2f} s, {int(new.sum())} control samples (median step "
             f"{np.median(gz['dt'][new][1:]) * 1e3:.1f} ms, max {gz['dt'][new][1:].max() * 1e3:.1f} ms)"
             + (f"; **ABORTED: {abort}**" if abort else "") + ".",
             f"Leader tracking in Gazebo (true - reference): median {np.median(np.linalg.norm(gz['L_true'] - gz['L_ref'], axis=1)[k]):.3f} m, "
             f"max {np.linalg.norm(gz['L_true'] - gz['L_ref'], axis=1)[k].max():.3f} m. Metrics over t >= {a.t0:g} s.", "",
             "| Follower | Quantity | Python median / max / RMS | Gazebo median / max / RMS |", "|---|---|---|---|"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for col, j in enumerate((2, 3)):
        py = np.load(d / "python_ref" / f"f{j}_s{a.seed}_1000hz.npz")
        x_star = float(py["x_star"])
        tp = py["t"]
        kp = tp >= a.t0
        fe_py = x_star * np.linalg.norm(py["e"], axis=1)
        fe_gz = x_star * np.linalg.norm(gz[f"F{j}_e"], axis=1)
        ve_py = np.linalg.norm(py["v_ij"] - py["v_hat"], axis=1)
        ve_gz = np.linalg.norm(gz[f"F{j}_v_ij"] - gz[f"F{j}_z"][:, 3:6], axis=1)
        mu_py, mu_gz = np.linalg.norm(py["mu"], axis=1), np.linalg.norm(gz[f"F{j}_mu"], axis=1)
        for name, xp, xg in (("formation error (m)", fe_py[kp], fe_gz[k]),
                             ("velocity estimate error (m/s)", ve_py[kp], ve_gz[k]),
                             ("abs(mu) (N)", mu_py[kp[:-1]], mu_gz[k])):
            sp, sg = stats(xp), stats(xg)
            lines.append(f"| f{j} | {name} | {sp[0]:.3f} / {sp[1]:.3f} / {sp[2]:.3f} | {sg[0]:.3f} / {sg[1]:.3f} / {sg[2]:.3f} |")
        r_py = mu_rate(tp[:-1][kp[:-1]], py["mu"][kp[:-1]])
        r_gz = mu_rate(t[k], gz[f"F{j}_mu"][k])
        lines.append(f"| f{j} | mean abs(d mu/dt) (N/s) | {r_py:.3f} | {r_gz:.3f} |")
        tilt = np.degrees(np.arccos(np.cos(gz[f"F{j}_euler"][:, 0]) * np.cos(gz[f"F{j}_euler"][:, 1])))
        lines.append(f"| f{j} | tilt (deg), Gazebo only | | {np.median(tilt[k]):.2f} / {tilt[k].max():.2f} / - |")
        axs[0, col].plot(tp, fe_py, color="#2a78d6", label="Python")
        axs[0, col].plot(t[new], fe_gz[new], color="#eb6834", label="Gazebo + PX4")
        axs[1, col].plot(tp, ve_py, color="#2a78d6")
        axs[1, col].plot(t[new], ve_gz[new], color="#eb6834")
        axs[2, col].plot(tp[:-1], mu_py, color="#2a78d6")
        axs[2, col].plot(t[new], mu_gz[new], color="#eb6834")
        axs[0, col].set_title(f"follower {j}", fontsize=10, loc="left")
    axs[0, 0].set_ylabel("formation error (m)"), axs[1, 0].set_ylabel("||v_ij - v_hat|| (m/s)")
    axs[2, 0].set_ylabel("|mu| (N)")
    axs[0, 0].legend(fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=0.3)
    for ax in axs[2]:
        ax.set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(d / a.sub / f"g2_seed{a.seed}_check.png", dpi=110)
    lines.append("")
    lines.append(f"Frame offsets world - PX4 local (m): {np.round(gz['offsets'], 3).tolist()}")
    (d / a.sub / f"g2_seed{a.seed}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {d / a.sub / f'g2_seed{a.seed}_summary.md'} and the figure")


if __name__ == "__main__":
    main()
