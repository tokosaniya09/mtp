"""G3 comparison (docs/gazebo_plan.md, G3) [Eng]: Gazebo + PX4 flights with the noisy camera, UWB and timed gaps vs
their Python twins (same leader, seed, noise streams).

    .\\.venv\\Scripts\\python.exe scripts\\gazebo\\g3_compare.py [--seed 100] [--scenarios A5,A2]

Inputs: results/gazebo/g3/g3_<scenario>_<method>_seed<seed>.npz (ROS node, fly_g3.sh; the 'always' flight is
g3_always_always_seed<seed>.npz and serves both scenarios) and the Python twins
results/gazebo/g3/python_ref/<scenario>_f<j>/<method>.npz (run_phase2.py --scenario A --t-hidden 2|5 --seed <seed>
--methods always,ours_c1t,kf --cam-px 0.5 --cam-vel kf).
Gazebo's true relative velocity is taken from Gazebo's positions (`true_rel_velocity`), not from PX4's velocity
estimates (their vertical error is ~0.1 m/s in G3).
Metrics as run_phase2.summarise (t >= 0 over the whole 50 s run): formation error ||x* e|| (true) median / max;
extra formation max = max - max of the 'always' run on the same platform (so Gazebo's drag lag cancels); estimate
errors while hidden ||x* (e - e_hat)|| (m), ||v_ij - v_hat|| (m/s) and its slow part (1 s low-pass, D64);
command rate RMS while hidden ||d mu / dt|| (N/s) [Eng] on a 50 Hz grid for both platforms (Gazebo's controller runs
at the samples; Python's 1 kHz command is sampled every 20 ms, else noise steps between camera frames dominate).
Writes results/gazebo/g3/g3_seed<seed>_summary.md and g3_seed<seed>_check.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "gazebo" / "g3"
METHODS = ("always", "ours_c1t", "kf")
COLORS = {"always": "#e87ba4", "ours_c1t": "#2a78d6", "kf": "#7d55c7"}   # as run_phase2 COLORS
LABEL = {"always": "always visible", "ours_c1t": "ours", "kf": "Kalman filter"}


def lowpass(t, x, tau=1.0):
    """First-order low-pass per axis on a non-uniform grid (exact ZOH form), y(0) = 0 (as slow_velocity_error)."""
    y, out = np.zeros(x.shape[1]), np.empty_like(x)
    for k in range(len(t)):
        a = np.exp(-(t[k] - t[k - 1]) / tau) if k else 1.0
        y = a * y + (1.0 - a) * x[k]
        out[k] = y
    return out


def true_rel_velocity(t, p_lead, p_fol, win: float = 0.1):
    """True v_ij = d(p_i - p_j)/dt (world NED, m/s) from Gazebo's positions: resampled at 10 ms, smoothed with a
    centred `win` s moving average, differentiated, interpolated back to t [Eng]. The logged v_ij comes from PX4's
    velocity estimates, whose vertical error (~0.1 m/s RMS in G3) would otherwise count as estimation error."""
    tu = np.arange(t[0], t[-1], 0.01)
    d = np.array([np.interp(tu, t, (p_lead - p_fol)[:, i]) for i in range(3)]).T
    n = max(1, int(round(win / 0.01)))
    pad = np.pad(d, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    sm = np.array([np.convolve(pad[:, i], np.ones(n) / n, "valid") for i in range(3)]).T
    v = np.gradient(sm, tu, axis=0)
    return np.array([np.interp(t, tu, v[:, i]) for i in range(3)]).T


def series_gazebo(seed, scen, method, j):
    name = f"g3_always_always_seed{seed}.npz" if method == "always" else f"g3_{scen}_{method}_seed{seed}.npz"
    p = D / name
    if not p.exists():
        return None
    g = np.load(p, allow_pickle=False)
    k = g["new"].astype(bool)
    k[0] = True
    x_star = float(np.load(D / "python_ref" / f"{scen}_f{j}" / "always.npz")["x_star"])
    z = g[f"F{j}_z"][k]
    t = g["t"][k]
    return {"t": t, "e": g[f"F{j}_e"][k], "e_hat": z[:, 0:3], "v_ij": true_rel_velocity(t, g["L_true"][k], g[f"F{j}_true"][k]),
            "v_hat": z[:, 3:6],
            "vis": g[f"F{j}_visible"][k].astype(bool), "mu": g[f"F{j}_mu"][k], "x_star": x_star,
            "abort": str(g["abort"])}


def series_python(scen, method, j, step=20):
    p = D / "python_ref" / f"{scen}_f{j}" / f"{method}.npz"
    r = np.load(p)
    n = len(r["mu"])
    out = {"t": r["t"], "e": r["e"], "e_hat": r["e_hat"], "v_ij": r["v_ij"], "v_hat": r["v_hat"],
           "vis": r["visible"].astype(bool), "x_star": float(r["x_star"]), "abort": ""}
    idx = np.arange(0, n, step)
    out["mu_t"], out["mu50"] = r["t"][idx], r["mu"][idx]
    out["mu"] = np.vstack([r["mu"], r["mu"][-1:]])
    return out


def metrics(s, form_always_max=None):
    fe = s["x_star"] * np.linalg.norm(s["e"], axis=1)
    hid = ~s["vis"]
    ep = s["x_star"] * np.linalg.norm(s["e"] - s["e_hat"], axis=1)
    ev = np.linalg.norm(s["v_ij"] - s["v_hat"], axis=1)
    slow = np.linalg.norm(lowpass(s["t"], s["v_ij"] - s["v_hat"]), axis=1)
    mt, mu = (s["mu_t"], s["mu50"]) if "mu50" in s else (s["t"], s["mu"])
    rate = np.linalg.norm(np.diff(mu, axis=0), axis=1) / np.diff(mt)
    hid_mu = np.interp(mt[:-1], s["t"], hid.astype(float)) > 0.5
    m = {"form_med": np.median(fe), "form_max": fe.max(),
         "est_pos_max_hid": ep[hid].max() if hid.any() else np.nan,
         "est_vel_max_hid": ev[hid].max() if hid.any() else np.nan,
         "slow_vel_max_hid": slow[hid].max() if hid.any() else np.nan,
         "mu_rate_rms_hid": float(np.sqrt(np.mean(rate[hid_mu] ** 2))) if hid_mu.any() else np.nan,
         "mu_rate_rms_vis": float(np.sqrt(np.mean(rate[~hid_mu] ** 2))),
         "hidden_s": float(np.sum(np.diff(s["t"])[hid[:-1]]))}
    if form_always_max is not None:
        m["extra_form_max"] = m["form_max"] - form_always_max
    return m, fe


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--scenarios", default="A5,A2")
    a = ap.parse_args(argv)
    scens = a.scenarios.split(",")
    lines = [f"# G3 seed {a.seed}: Gazebo + PX4 vs Python twin (noisy camera 0.5 px, UWB, timed gaps)", "",
             "Python -> Gazebo. extra = formation max - formation max of the 'always' run on the same platform. "
             "Estimate errors and command rate while the leader is hidden; command rate on a 50 Hz grid.", "",
             "| scenario | follower | method | formation median (m) | formation max (m) | extra formation max (m) | "
             "est. pos. max (m) | est. vel. max (m/s) | slow vel. max (m/s) | cmd rate hidden (N/s) | "
             "cmd rate visible (N/s) | hidden (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(len(scens), 2, figsize=(12, 3.6 * len(scens)), squeeze=False, sharex=True)
    for si, scen in enumerate(scens):
        for ji, j in enumerate((2, 3)):
            ax = axes[si, ji]
            ref = {}
            for plat in ("py", "gz"):
                s = series_python(scen, "always", j) if plat == "py" else series_gazebo(a.seed, scen, "always", j)
                if s is not None:
                    ref[plat] = metrics(s)[0]["form_max"]
            shade_done = False
            for method in METHODS:
                cells, abort = {}, ""
                for plat in ("py", "gz"):
                    s = series_python(scen, method, j) if plat == "py" else series_gazebo(a.seed, scen, method, j)
                    if s is None:
                        continue
                    abort = abort or s["abort"]
                    m, fe = metrics(s, ref.get(plat) if method != "always" else None)
                    cells[plat] = m
                    ax.plot(s["t"], fe, color=COLORS[method], lw=1.3 if plat == "gz" else 1.0,
                            ls="-" if plat == "gz" else "--", label=f"{LABEL[method]} ({'Gazebo' if plat == 'gz' else 'Python'})")
                    if method != "always" and not shade_done:
                        hid = ~s["vis"]
                        edges = np.flatnonzero(np.diff(np.r_[0, hid.astype(int), 0]))
                        for b, e in zip(edges[::2], edges[1::2]):
                            ax.axvspan(s["t"][b], s["t"][min(e, len(s["t"]) - 1)], color="#f0efec", zorder=0)
                        shade_done = True
                if not cells:
                    continue

                def cell(key, fmt="{:.2f}"):
                    v = [cells[p].get(key, np.nan) if p in cells else np.nan for p in ("py", "gz")]
                    return " -> ".join("-" if np.isnan(x) else fmt.format(x) for x in v)
                lines.append(f"| {scen} | {j} | {method} | {cell('form_med')} | {cell('form_max')} | "
                             f"{cell('extra_form_max')} | {cell('est_pos_max_hid')} | {cell('est_vel_max_hid')} | "
                             f"{cell('slow_vel_max_hid')} | {cell('mu_rate_rms_hid', '{:.1f}')} | "
                             f"{cell('mu_rate_rms_vis', '{:.1f}')} | {cell('hidden_s', '{:.1f}')} |"
                             + (f" ABORT: {abort}" if abort else ""))
            ax.set_title(f"{scen}, follower {j}: formation error (grey = leader hidden)", fontsize=10)
            ax.set_ylabel("m")
            ax.grid(color="#e6e5e0", lw=0.6)
            if si == len(scens) - 1:
                ax.set_xlabel("t (s)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(D / f"g3_seed{a.seed}_check.png", dpi=130)
    (D / f"g3_seed{a.seed}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
