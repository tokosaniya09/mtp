"""Diagnostic for D84: which camera-noise path hurts ours_c1t (tuned C1) under the noisy camera (note 7)?

[Eng] Diagnostic only; the method and the simulator are unchanged. A `DiagCamera` is the note 7 camera with switches
that remove the noise from one path at a time; a parallel differentiator on the noise-free frames gives a clean
e_dot with the same frame rate and lag (N7.2), so 'clean' differs from 'noisy' only by the noise:

    exact     exact camera (D15), every step (camera=None)
    noisy     note 7 camera, sigma_px 0.5, 30 Hz, tau_d 0.2 s (as run 3)
    cleanvel  noisy position frames, clean e_dot           (observer (6) and C1 filter (N4.1) get the clean rate)
    cleanpos  clean position frames, noisy e_dot           (handover e_hat <- e_m, calibration, controller clean)
    obsvel    clean e_dot to the base observer (6) only, noisy to the C1 filter
    c1vel     clean e_dot to the C1 filter (N4.1) only, noisy to the observer
    nodepth   noise across the line of sight only (depth noise 0), both paths
    kfvel     note 7 camera with the note 8 camera velocity filter (the fix, D86; --variants noisy,kfvel)
    kfhand    kfvel, and at each loss of sight v_hat <- the camera filter's velocity (instead of the observer's)
    kfhand_a  kfhand, and also C1's a_hat <- the camera filter's leader acceleration

Each variant runs ours_c1t and the 'always' reference (same camera, so 'extra' removes the controller's own share).
Metrics: extra formation max (m), estimation max while hidden (m), velocity error at the moments the leader is lost
(max over the gaps, m/s) and velocity error RMS while visible (m/s).

    .\\.venv\\Scripts\\python.exe scripts\\diag_camnoise.py [--cases B1:3,A2:3] [--seeds 100,101,102]
Output: results/phase3/camnoise/diag/{rows.csv,summary.txt}
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vsfc.camera_noise import NoisyCamera                          # noqa: E402
from vsfc.differentiator import FilteredDifferentiator            # noqa: E402

OUT = ROOT / "results" / "phase3" / "camnoise" / "diag"
VARIANTS = ("exact", "noisy", "cleanvel", "cleanpos", "obsvel", "c1vel", "nodepth")


class DiagCamera(NoisyCamera):
    """NoisyCamera with per-path noise switches (see module docstring); also keeps the clean frame and rate."""

    def __init__(self, *a, clean_pos=False, clean_vel=False, no_depth=False, **k):
        super().__init__(*a, **k)
        self.clean_pos, self.clean_vel, self.no_depth = clean_pos, clean_vel, no_depth
        self.diff_clean = FilteredDifferentiator(self.dt, self.diff.a * self.dt / (1.0 - self.diff.a))
        self.e_clean = self.e_dot_clean = self.e_noisy = None

    def _frame(self, e_true, R_j):
        if self.no_depth:
            r_v = self.x_star * (np.asarray(e_true, float) + self.s_star)
            c = R_j.T @ r_v
            if not c[0] > 0.0:
                raise ValueError(f"sphere is not in front of the camera (depth x = {c[0]} <= 0)")
            _, s_lat = self.sigmas(float(c[0]))
            n = self.rng.standard_normal(3) * np.array([0.0, s_lat, s_lat])
            self.r_m = R_j @ (c + n)
            self.R_c = self.covariance(self.r_m, R_j)
            self.e_m = self.r_m / self.x_star - self.s_star
        else:
            super()._frame(e_true, R_j)
        self.e_clean = np.asarray(e_true, float).copy()
        self.e_noisy = self.e_m.copy()

    def start(self, e_true, R_j, e_dot0):
        self._frame(e_true, R_j)
        self.e_dot_m = self.diff.reset(self.e_noisy, e_dot0)
        self.e_dot_clean = self.diff_clean.reset(self.e_clean, e_dot0)
        self._count = 0
        self._apply()
        return True

    def step(self, e_true, R_j, thrust_vec=None):                 # 'diff' velocity only: thrust unused
        self._count += 1
        if self._count < self.every:
            return False
        self._count = 0
        self._frame(e_true, R_j)
        self.e_dot_m = self.diff.update(self.e_noisy)
        self.e_dot_clean = self.diff_clean.update(self.e_clean)
        self._apply()
        return True

    def _apply(self):
        if self.clean_pos:
            self.e_m = self.e_clean.copy()
        if self.clean_vel:
            self.e_dot_m = self.e_dot_clean.copy()


def make_camera(variant, args, case, fol):
    if variant == "exact":
        return None
    if variant in ("kfvel", "kfhand", "kfhand_a"):                # the note 8 fix (D86), as in run_phase2
        return NoisyCamera(fol.x_star, fol.s_star, sigma_px=0.5, rate_hz=args.cam_hz, tau_d=args.cam_tau, h=args.h,
                           focal=fol.focal_length, pitch=args.cam_pitch, sphere_radius=case.sphere_radius,
                           seed=args.seed + 2000, vel_mode="kf", q_jerk=args.cam_q, mass=fol.mass, g=case.g)
    flags = {"cleanvel": {"clean_vel": True}, "cleanpos": {"clean_pos": True}, "nodepth": {"no_depth": True}}
    return DiagCamera(fol.x_star, fol.s_star, sigma_px=0.5, rate_hz=args.cam_hz, tau_d=args.cam_tau, h=args.h,
                      focal=fol.focal_length, pitch=args.cam_pitch, sphere_radius=case.sphere_radius,
                      seed=args.seed + 2000, **flags.get(variant, {}))


def route_clean_rate(est, cam, to):
    """obsvel / c1vel: give the clean e_dot to one consumer only (the other keeps the camera's noisy e_dot)."""
    # observer / filter objects are frozen dataclasses: reroute at the estimator (instance attributes shadow methods)
    if est.accel_filter is None:                                  # 'always' (base observer only)
        orig = est.derivatives
        est.derivatives = lambda t, z, e, ed, th: orig(t, z, e, cam.e_dot_clean if est.visible else ed, th)
        return
    orig_c1, orig_begin = est._derivatives_c1, est.begin_step

    def c1(t, z, e, ed, th):
        if not est.visible:
            return orig_c1(t, z, e, ed, th)
        ed_obs, ed_c1 = (cam.e_dot_clean, ed) if to == "observer" else (ed, cam.e_dot_clean)
        out = np.zeros(13)
        out[0:7] = est.observer.derivatives(z[0:7], e, ed_obs, th)
        q_dot = est.accel_filter.derivatives(np.concatenate([z[10:13], z[7:10]]), ed_c1, th)
        out[10:13], out[7:10] = q_dot[0:3], q_dot[3:6]
        return out

    def begin(t, vis, z, e, ed=None):                             # ed is used only by the C1 restart (N4.1)
        if to == "c1" and vis and ed is not None:
            ed = cam.e_dot_clean
        return orig_begin(t, vis, z, e, ed)

    est._derivatives_c1, est.begin_step = c1, begin


def run_job(job):
    import run_phase2 as rp
    from vsfc.config import load_case_study
    from vsfc.sim.phase2 import simulate_phase2
    from final_stats import SCENARIO_ARGS, weights_path

    scenario, follower, seed, variant, method = job
    t0 = time.time()
    argv = SCENARIO_ARGS[scenario] + ["--follower", str(follower), "--seed", str(seed), "--world-seed", str(seed),
                                      "--zeta", "0.2", "--T", "50", "--outer-weights",
                                      str(weights_path("paper", follower)), "--cam-px", "0.5"]
    if "_tc" in variant:                                          # e.g. kfhand_a_tc0.5: switch time override (s)
        argv += ["--tau-c", variant.split("_tc")[1]]
        base = variant.split("_tc")[0]
    else:
        base = variant
    args = rp.make_parser().parse_args(argv)
    case = load_case_study()
    fol, scen, _, system = rp.setup(args, case)
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    ctrl, est, uwb, vis, _ = rp.build(args, method, case, fol, scen)
    cam = make_camera(base, args, case, fol)
    if base in ("obsvel", "c1vel") and method == "ours_c1t":
        route_clean_rate(est, cam, "observer" if base == "obsvel" else "c1")
    if base == "obsvel" and method == "always":
        route_clean_rate(est, cam, "observer")
    if base in ("kfhand", "kfhand_a") and method == "ours_c1t":
        orig_begin = est.begin_step

        def begin(t, vis, z, e, ed=None):
            losing = est.visible and not vis
            z = orig_begin(t, vis, z, e, ed)
            if losing and cam.x is not None:                     # handover from the camera filter (note 8 state)
                z[3:6] = cam.x[3:6]
                if base == "kfhand_a":
                    z[7:10] = cam.x[6:9]
            return z

        est.begin_step = begin
    tr = simulate_phase2(system, ctrl, est, vis, uwb, x0, 50.0, args.h, camera=cam)
    s = rp.summarise(tr, None, None)
    ve = np.linalg.norm(tr.v_hat - tr.v_ij, axis=1)
    lost = np.flatnonzero(tr.visible[:-1] & ~tr.visible[1:]) + 1
    row = {"scenario": scenario, "follower": follower, "seed": seed, "variant": variant, "method": method,
           "form_max": float(s["form_max"]), "est_pos_max_hidden": float(s.get("est_pos_max_hidden", np.nan)),
           "vel_err_at_loss_max": float(ve[lost].max()) if lost.size else np.nan,
           "vel_err_at_loss_mean": float(ve[lost].mean()) if lost.size else np.nan,
           "vel_err_rms_visible": float(np.sqrt(np.mean(ve[tr.visible] ** 2))), "n_gaps": int(lost.size)}
    print(f"done {scenario} f{follower} s{seed} {variant} {method} in {time.time() - t0:.0f} s", flush=True)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="B1:3,A2:3")
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args(argv)
    cases = [(c.split(":")[0], int(c.split(":")[1])) for c in a.cases.split(",")]
    jobs = [(sc, f, int(s), v, m) for sc, f in cases for s in a.seeds.split(",") for v in a.variants.split(",")
            for m in ("ours_c1t", "always")]
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(run_job, jobs, chunksize=1))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ref = {(r["scenario"], r["follower"], r["seed"], r["variant"]): r for r in rows if r["method"] == "always"}
    lines = ["ours_c1t, mean over seeds: extra formation max (m) | est. max hidden (m) | vel. error at loss, mean / max "
             "(m/s) | vel. error RMS visible (m/s)", ""]
    for sc, fo in cases:
        for v in a.variants.split(","):
            rs = [r for r in rows if (r["scenario"], r["follower"], r["variant"], r["method"]) == (sc, fo, v, "ours_c1t")]
            ex = [r["form_max"] - ref[(sc, fo, r["seed"], v)]["form_max"] for r in rs]
            m = lambda k: np.mean([r[k] for r in rs])
            lines.append(f"{sc:3s} f{fo} {v:9s} extra {np.mean(ex):6.3f} [{np.max(ex):6.3f}]  est {m('est_pos_max_hidden'):.3f}"
                         f"  vel@loss {m('vel_err_at_loss_mean'):.3f} / {m('vel_err_at_loss_max'):.3f}"
                         f"  vel_vis {m('vel_err_rms_visible'):.3f}")
        lines.append("")
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
