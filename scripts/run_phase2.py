"""Phase 2 components 7-8: closed-loop runs with the learned controller, scenario A (gap timetable) or B1 / B2
(obstacle worlds: line of sight + field of view) (D50, D51, D52).

Runs the full cascade (plant (1), learned outer and attitude policies from Phase 1) with the switched estimator
(note 2), UWB range + biased direction (eqs. (8)-(9)) and a visibility model, for several estimator variants, and
writes per-run .npz, a summary table and a diagnostic figure.

Methods: ours (two-stage + bias calibration), no_calib, predict (camera-only prediction), frozen (estimate held),
always (ours with full visibility: the reference for the extra formation error, D50).
Option C1 (D63, maths note 4): ours_c1 / no_calib_c1 = leader-acceleration filter while visible (N4.1) and the
acceleration-aware hidden estimator (N4.2)-(N4.3); settings --omega-a, --fade, --omega-v, --jerk. 'ours' is the
note 2 estimator (constant-velocity leader while hidden) until C1 is final.
Kalman filter baseline (D72, maths note 6): kf (constant-acceleration model) / kf_cv (constant-velocity model);
settings --kf-q, --kf-q-cv.
Camera-noise check (K-c, maths note 7): --cam-px > 0 replaces the exact camera by a noisy one (--cam-hz, --cam-tau,
--cam-pitch); the Kalman baselines then use the camera position only.

Run (PowerShell), one follower per process, in the background for long runs:
    .\\.venv\\Scripts\\python.exe scripts\\run_phase2.py --follower 2 --out gap5_f2
    .\\.venv\\Scripts\\python.exe scripts\\run_phase2.py --scenario B1 --follower 2
    .\\.venv\\Scripts\\python.exe scripts\\run_phase2.py --scenario B2 --follower 3 --world-only
Writes results/phase2/<out>/{<method>.npz, summary.csv, summary.txt, errors.png}; for B also world.png (top view:
obstacles, paths, where the leader was hidden). --world-only: world.png from the nominal paths, no simulation.
Default <out>: gap5_f<n> (A), b1_f<n> / b2_f<n> / b1t_f<n> / b2t_f<n> (B; T = turning versions, D53).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
import numpy as np                                             # noqa: E402
from matplotlib.patches import Circle, Rectangle               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_outer_loop import build_problem                    # noqa: E402
from vsfc.config import load_case_study                       # noqa: E402
from vsfc.controllers.cascade import CascadeController        # noqa: E402
from vsfc.controllers.thrust_mapping import ReferenceGenerator  # noqa: E402
from vsfc.acceleration_filter import AccelerationFilter       # noqa: E402
from vsfc.camera_noise import NoisyCamera                     # noqa: E402
from vsfc.hidden_estimator import (AccelHiddenEstimator, TwoStageHiddenEstimator, switch_time,  # noqa: E402
                                   switch_time_jerk, switch_time_start_error, switch_time_typical)
from vsfc.kalman_baseline import KalmanBaselineEstimator      # noqa: E402
from vsfc.observer import AdaptiveVelocityObserver            # noqa: E402
from vsfc.rl.offpolicy_irl import policy                      # noqa: E402
from vsfc.sim.cascade import CascadeSystem                    # noqa: E402
from vsfc.sim.inner_loop import build_inner_problem           # noqa: E402
from vsfc.sim.leaders import ManoeuvringLeader                # noqa: E402
from vsfc.sim.phase2 import simulate_phase2                   # noqa: E402
from vsfc.sim.visibility import AlwaysVisible, GapSchedule, GeometricVisibility, hidden_intervals  # noqa: E402
from vsfc.sim.world import MARKER_RADIUS, SCENARIOS, Box, Pillar, nominal_paths  # noqa: E402
from vsfc.switched_estimator import SwitchedEstimator         # noqa: E402
from vsfc.uwb import UWBSensor                                # noqa: E402

METHODS = {"ours": ("two_stage", True), "no_calib": ("two_stage", False), "predict": ("predict", True),
           "frozen": ("frozen", True), "always": ("two_stage", True),
           "ours_c1": ("two_stage", True), "no_calib_c1": ("two_stage", False),
           "ours_c1t": ("two_stage", True), "no_calib_c1t": ("two_stage", False)}
# 'ours_c1t' / 'no_calib_c1t' = C1 after tuning (D76-D79), the paper's final runs (D80); same code as ours_c1, new
# names so their job files in results/phase3/final/ do not collide with the untuned ours_c1 runs (omega_a 0.75, D75)
C1_METHODS = ("ours_c1", "no_calib_c1", "ours_c1t", "no_calib_c1t")
KF_METHODS = {"kf": "ca", "kf_cv": "cv"}        # Kalman filter baseline (D72, maths note 6): method -> model
# validated categorical slots 1-5 (light), dataviz palette; colour follows the method, never its rank
# (C1 variants share their parent's colour with a distinct dash; diagnostic figures only)
COLORS = {"ours": "#2a78d6", "no_calib": "#eb6834", "predict": "#1baf7a", "frozen": "#eda100", "always": "#e87ba4",
          "ours_c1": "#2a78d6", "no_calib_c1": "#eb6834", "ours_c1t": "#2a78d6", "no_calib_c1t": "#eb6834",
          "kf": "#7d55c7", "kf_cv": "#7d55c7"}
STYLES = {"ours": "-", "no_calib": "--", "predict": "-.", "frozen": ":", "always": (0, (1, 1)),
          "ours_c1": (0, (6, 2)), "no_calib_c1": (0, (2, 2, 6, 2)), "ours_c1t": (0, (6, 2)),
          "no_calib_c1t": (0, (2, 2, 6, 2)), "kf": (0, (4, 1, 1, 1)),
          "kf_cv": (0, (8, 2, 1, 2))}
INK, MUTED, GRID, SHADE = "#2b2b2a", "#6b6a64", "#e6e5e0", "#f0efec"


def build(args, method, case, fol, scen=None):
    lo_po = build_problem(case, fol)
    wo = np.load(getattr(args, "outer_weights", None) or ROOT / "results" / "phase1_5" / f"weights_f{fol.id}.npz")
    pi_ = build_inner_problem(fol, case.learning_inner.critic_degrees, case.learning_inner.actor_degrees)
    wi = np.load(ROOT / "results" / "phase1_6" / "weights_att_A.npz")
    ctrl = CascadeController(lambda d: policy(lo_po, wo["W_a"], d), lambda xe: policy(pi_, wi["W_a"], xe),
                             ReferenceGenerator.from_case_study(case, fol, dt=args.h))
    tau_c = getattr(args, "tau_c", None)
    if method in C1_METHODS:
        return (ctrl, *_build_c1(args, method, case, fol, scen, tau_c))
    if method in KF_METHODS:
        return (ctrl, _build_kf(args, method, case, fol), *_sensors(args, method, scen), float("nan"))
    if tau_c is None and getattr(args, "tau_rule", "typical") == "worst":           # (N2.6), worst case
        w_bar = np.linalg.norm(fol.delta) * np.deg2rad(args.design_angle_deg) + args.range_sigma
        tau_c = switch_time(args.omega, args.zeta, w_bar)
    elif tau_c is None:                                                            # (N2.8), D55: typical noise
        sigma_w = max(np.linalg.norm(fol.delta) * np.deg2rad(args.dir_sigma_deg) / np.sqrt(2.0), args.range_sigma)
        tau_c = switch_time_typical(args.omega, args.zeta, sigma_w, 1.0 / args.uwb_hz)
    hid = TwoStageHiddenEstimator(fol.x_star, fol.s_star, fol.mass, case.g, omega=args.omega, tau_c=tau_c)
    mode, calib = METHODS[method]
    est = SwitchedEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), hid, fol.s_star,
                            hidden_mode=mode, calibrate=calib)
    return (ctrl, est, *_sensors(args, method, scen), hid.tau_c)


def _uwb_sigma_w(args, fol) -> float:
    """Per-axis UWB position noise (m), as in (N2.8) (D55)."""
    return max(np.linalg.norm(fol.delta) * np.deg2rad(args.dir_sigma_deg) / np.sqrt(2.0), args.range_sigma)


def _build_c1(args, method, case, fol, scen, tau_c):
    """C1 (D63, maths note 4): (N4.1) filter + (N4.2)-(N4.3) hidden estimator. tau_c from the jerk rule (note 4 §5,
    K-f) with design jerk J = --jerk, default zeta x 1 rad/s [Eng], unless --tau-c is given."""
    if tau_c is None:
        J = args.jerk if getattr(args, "jerk", None) is not None else args.zeta * 1.0
        cam = make_camera(args, case, fol)
        if cam is not None and cam.vel_mode == "kf":              # note 8 §7, (N8.4): start errors of the filter
            s_v, s_a = cam.steady_state_std(float(np.linalg.norm(fol.delta)))
            tau_c = switch_time_start_error(args.omega, args.omega_a, J, _uwb_sigma_w(args, fol), 1.0 / args.uwb_hz,
                                            s_v, s_a)
        else:
            tau_c = switch_time_jerk(args.omega, args.omega_a, J, _uwb_sigma_w(args, fol), 1.0 / args.uwb_hz)
    hid = AccelHiddenEstimator(fol.x_star, fol.s_star, fol.mass, case.g, omega=args.omega, omega_a=args.omega_a,
                               lam=args.fade, tau_c=tau_c)
    filt = AccelerationFilter(fol.x_star, fol.mass, case.g, omega_v=args.omega_v)
    mode, calib = METHODS[method]
    est = SwitchedEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), hid, fol.s_star,
                            hidden_mode=mode, calibrate=calib, accel_filter=filt)
    return (est, *_sensors(args, method, scen), hid.tau_c)


def _build_kf(args, method, case, fol):
    """Kalman filter baseline (D72, maths note 6): 'kf' constant acceleration (q = --kf-q, m^2/s^5), 'kf_cv'
    constant velocity (q = --kf-q-cv, m^2/s^3); UWB noise from the sensor settings (N6.3); our bias calibration."""
    model = KF_METHODS[method]
    q = args.kf_q if model == "ca" else args.kf_q_cv
    cam_mode = "pos" if getattr(args, "cam_px", 0.0) > 0.0 else "pos_vel"          # note 7 §4 (i) with a noisy camera
    return KalmanBaselineEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), fol.s_star, fol.x_star,
                                   fol.mass, case.g, model=model, q=q, sigma_d=args.range_sigma,
                                   sigma_theta=np.deg2rad(args.dir_sigma_deg), h=args.h, p0=(0.1, 0.2, args.zeta),
                                   cam_mode=cam_mode)


def make_camera(args, case, fol):
    """Camera for a run: None = exact (D15, every run before K-c); with --cam-px > 0 a NoisyCamera (maths note 7),
    its noise stream seeded by the run seed (independent of the UWB stream, seed + 1000)."""
    if getattr(args, "cam_px", 0.0) <= 0.0:
        return None
    return NoisyCamera(fol.x_star, fol.s_star, sigma_px=args.cam_px, rate_hz=args.cam_hz, tau_d=args.cam_tau,
                       h=args.h, focal=fol.focal_length, pitch=args.cam_pitch, sphere_radius=case.sphere_radius,
                       seed=args.seed + 2000, vel_mode=getattr(args, "cam_vel", "diff"),
                       q_jerk=getattr(args, "cam_q", 0.013), mass=fol.mass, g=case.g)


def _sensors(args, method, scen):
    """(UWB sensor, visibility model) for a run."""
    uwb = UWBSensor(range_sigma=args.range_sigma, dir_sigma=np.deg2rad(args.dir_sigma_deg),
                    bias=np.deg2rad([0.0, 0.0, args.bias_deg]), rate_hz=args.uwb_hz, seed=args.seed + 1000,
                    nlos_range_bias=args.nlos_range_bias, nlos_dir_sigma=np.deg2rad(args.nlos_dir_sigma_deg))
    if method == "always":
        vis = AlwaysVisible()
    elif scen is None:
        vis = GapSchedule(args.t_first, args.t_hidden, args.t_visible, args.n_gaps)
    else:
        vis = GeometricVisibility(scen.world, np.deg2rad(args.fov_h_deg), np.deg2rad(args.fov_v_deg), MARKER_RADIUS)
    return uwb, vis


def follower_positions(system, tr):
    """p_j = p_i + h_i - x* (s* + e): inverse of the feature definition (eq. (2) with D19), (K+1, 3) m."""
    p_i = np.array([system.leader.state(t)[0] for t in tr.t])
    return p_i + system.h_i - tr.x_star * (system.s_star + tr.e)


def summarise(tr, ref, clearance=None):
    hidden = ~tr.visible
    gaps = hidden_intervals(tr.t, tr.visible)
    lengths = [b - a for a, b in gaps]
    between = [gaps[k + 1][0] - gaps[k][1] for k in range(len(gaps) - 1)]
    row = {"est_pos_max_hidden": tr.est_pos_error[hidden].max() if hidden.any() else 0.0,
           "est_pos_mean_hidden": tr.est_pos_error[hidden].mean() if hidden.any() else 0.0,
           "est_vel_max_hidden": tr.est_vel_error[hidden].max() if hidden.any() else 0.0,
           "est_vel_slow_max_hidden": slow_velocity_error(tr)[hidden].max() if hidden.any() else 0.0,
           "form_max": tr.formation_error.max(), "form_rms": float(np.sqrt(np.mean(tr.formation_error ** 2))),
           "n_gaps": len(gaps), "hidden_total": float(np.sum(lengths)), "gap_max": max(lengths, default=0.0),
           "visible_between_min": min(between, default=0.0)}
    if ref is not None:
        row["extra_form_max"] = row["form_max"] - ref.formation_error.max()
        row["extra_form_rms"] = row["form_rms"] - float(np.sqrt(np.mean(ref.formation_error ** 2)))
    if clearance is not None:
        row["min_clearance"] = float(clearance.min())
    row.update(smoothness(tr, ref, hidden))
    return row


SLOW_TAU = 1.0   # s, [Eng] (D64): low-pass time constant of the 'slow' velocity error, about the controller's
                 # faster closed-loop time constant (poles -0.26, -0.82 1/s, Phase 1.5)


def slow_velocity_error(tr, tau: float = SLOW_TAU) -> np.ndarray:
    """||LPF(v_ij - v_hat)|| (m/s), first-order low-pass with time constant tau applied per axis over the whole run
    (exact discrete form on the step grid). D61/D63: the formation follows the slow part of the velocity error;
    zero-mean noise is filtered out by the closed loop."""
    from scipy.signal import lfilter
    a = np.exp(-(tr.t[1] - tr.t[0]) / tau)
    y = lfilter([1.0 - a], [1.0, -a], tr.v_ij - tr.v_hat, axis=0)      # y_k = a y_(k-1) + (1 - a) x_k, y_(-1) = 0
    return np.linalg.norm(y, axis=1)


def smoothness(tr, ref, hidden):
    """[Eng] D57: command and attitude smoothness over the hidden steps, for tr and for ref over the same window.
    mu_rate: RMS ||d mu/dt|| (N/s, outer-loop command); body_rate: RMS ||omega_b|| (rad/s); torque: RMS ||u|| (N m)."""
    out = {}
    if tr.omega_b is None or not hidden.any():
        return out
    h = tr.t[1] - tr.t[0]
    steps = hidden[:-1]                                            # step k starts at t_k
    for name, run in (("", tr), ("_ref", ref)):
        if run is None or run.omega_b is None:
            continue
        mu_rate = np.linalg.norm(np.diff(run.mu, axis=0), axis=1) / h          # (K-1,), step k -> k+1
        out[f"mu_rate_rms_hidden{name}"] = float(np.sqrt(np.mean(mu_rate[steps[:-1]] ** 2)))
        out[f"body_rate_rms_hidden{name}"] = float(np.sqrt(np.mean(np.sum(run.omega_b[hidden] ** 2, axis=1))))
        out[f"torque_rms_hidden{name}"] = float(np.sqrt(np.mean(np.sum(run.u[steps] ** 2, axis=1))))
    return out


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def figure(runs, args, path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    shade_run = runs.get("ours") or next((tr for m, tr in runs.items() if m != "always"), None)
    shade = hidden_intervals(shade_run.t, shade_run.visible) if shade_run is not None else []
    for ax, key, ylab in ((axes[0], "est_pos_error", "estimation error (m)"),
                          (axes[1], "formation_error", "formation error (m)")):
        for a, b in shade:
            ax.axvspan(a, b, color=SHADE, linewidth=0)
        for m, tr in runs.items():
            if key == "est_pos_error" and m == "always":
                continue
            ax.plot(tr.t, getattr(tr, key), color=COLORS[m], linestyle=STYLES[m], linewidth=1.6, label=m)
        ax.set_ylabel(ylab, color=INK, fontsize=9)
        _style(ax)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False, ncol=5)
    axes[1].legend(loc="upper right", fontsize=8, frameon=False, ncol=5)
    axes[0].set_title(f"{args.scenario}, follower {args.follower}: shaded = leader hidden (ours); zeta = {args.zeta} "
                      f"m/s^2, UWB direction {args.dir_sigma_deg} deg noise + {args.bias_deg} deg bias",
                      fontsize=9, color=INK, loc="left")
    axes[1].set_xlabel("time (s)", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def world_figure(scen, leader_path, follower_path, hidden, args, path):
    """Top view: obstacles (grey), leader path, follower path; follower positions where the leader was hidden
    drawn thick. The formation offset is fixed in world axes (D52), so the sight line always points roughly +x."""
    fig, ax = plt.subplots(figsize=(5.2, 7.5))
    for o in scen.world.obstacles:
        if isinstance(o, Pillar):
            ax.add_patch(Circle(o.centre, o.radius, color=MUTED, linewidth=0))
        elif isinstance(o, Box):
            ax.add_patch(Rectangle(o.lo[:2], *(o.hi - o.lo)[:2], color=MUTED, linewidth=0))
    ax.plot(leader_path[:, 0], leader_path[:, 1], color=INK, linewidth=1.4, label="leader")
    ax.plot(follower_path[:, 0], follower_path[:, 1], color=COLORS["ours"], linewidth=1.0,
            label=f"follower {args.follower}")
    fp = np.where(hidden[:, None], follower_path, np.nan)
    ax.plot(fp[:, 0], fp[:, 1], color=COLORS["no_calib"], linewidth=3.0, label="leader hidden")
    for k in range(0, len(leader_path), max(1, len(leader_path) // 10)):     # a few sight lines
        ax.plot([follower_path[k, 0], leader_path[k, 0]], [follower_path[k, 1], leader_path[k, 1]],
                color=GRID, linewidth=0.8, zorder=0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=INK, fontsize=9)
    ax.set_ylabel("y (m)", color=INK, fontsize=9)
    ax.set_title(f"{scen.name} ({scen.notes}), follower {args.follower}", fontsize=9, color=INK, loc="left")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="A", choices=["A", "B1", "B2", "B1T", "B2T"])
    ap.add_argument("--world-seed", type=int, default=0, help="B1 pillar placement seed")
    ap.add_argument("--world-only", action="store_true", help="B: plot the world from nominal paths, no simulation")
    ap.add_argument("--fov-h-deg", type=float, default=90.0, help="camera field of view (D52)")
    ap.add_argument("--fov-v-deg", type=float, default=70.0)
    ap.add_argument("--nlos-range-bias", type=float, default=0.0, help="m, UWB when the direct path is blocked")
    ap.add_argument("--nlos-dir-sigma-deg", type=float, default=0.0)
    ap.add_argument("--follower", type=int, default=2)
    ap.add_argument("--methods", default="always,ours,no_calib,predict,frozen")
    ap.add_argument("--zeta", type=float, default=0.2, help="leader acceleration bound, m/s^2 (D50)")
    ap.add_argument("--t-first", type=float, default=8.0)
    ap.add_argument("--t-hidden", type=float, default=5.0)
    ap.add_argument("--t-visible", type=float, default=3.0)
    ap.add_argument("--n-gaps", type=int, default=4)
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--range-sigma", type=float, default=0.10)
    ap.add_argument("--dir-sigma-deg", type=float, default=5.0)
    ap.add_argument("--bias-deg", type=float, default=5.0)
    ap.add_argument("--design-angle-deg", type=float, default=5.0, help="direction accuracy assumed by the worst-case tau_c rule")
    ap.add_argument("--uwb-hz", type=float, default=20.0)
    ap.add_argument("--omega", type=float, default=1.5, help="stage-2 gain, 1/s (D58)")
    ap.add_argument("--tau-rule", choices=("typical", "worst"), default="typical",
                    help="switch-time rule: typical = (N2.8) (D55), worst = (N2.6)")
    ap.add_argument("--tau-c", type=float, default=None, help="override the switch time (s); default from --tau-rule")
    ap.add_argument("--omega-a", type=float, default=1.0, help="C1: stage-2 acceleration pole, 1/s (note 4 K-a; D76)")
    ap.add_argument("--fade", type=float, default=0.2, help="C1: stage-1 fade rate of a_hat, 1/s (note 4 K-b)")
    ap.add_argument("--omega-v", type=float, default=2.0, help="C1: visible acceleration filter speed, 1/s [Eng]")
    ap.add_argument("--jerk", type=float, default=None,
                    help="C1: design jerk for the tau_c rule (note 4 K-f), m/s^3; default zeta x 1 rad/s [Eng]")
    ap.add_argument("--kf-q", type=float, default=0.013,
                    help="kf: jerk PSD, m^2/s^5 (note 6 §6; tuned by sweep.py --param kf_q; 0.013 chosen, D73)")
    ap.add_argument("--kf-q-cv", type=float, default=0.13,
                    help="kf_cv: acceleration PSD, m^2/s^3 (note 6 §6; tuned by sweep.py --param kf_q_cv; 0.13 "
                         "chosen, D73)")
    ap.add_argument("--cam-px", type=float, default=0.0,
                    help="camera-noise check (K-c, maths note 7): detector noise in pixels; 0 = exact camera (D15)")
    ap.add_argument("--cam-hz", type=float, default=30.0, help="noisy camera frame rate, Hz (note 7 K7-a)")
    ap.add_argument("--cam-tau", type=float, default=0.2,
                    help="noisy camera: e_dot differentiator time constant, s (note 7 K7-b)")
    ap.add_argument("--cam-pitch", type=float, default=3.0e-6, help="noisy camera pixel pitch, m (note 7 K7-a)")
    ap.add_argument("--cam-vel", choices=("diff", "kf"), default="diff",
                    help="noisy camera e_dot source: 'diff' differenced frames (N7.2, run 3) or 'kf' the camera "
                         "velocity filter of maths note 8 (D86)")
    ap.add_argument("--cam-q", type=float, default=0.013,
                    help="note 8 filter jerk PSD, m^2/s^5 (= kf's q, D73/D83; not tuned for ours)")
    ap.add_argument("--outer-weights", default=None,
                    help="outer-loop weights .npz (default: the paper controller, results/phase1_5; D60 stiff: q_trial)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap


def setup(args, case):
    """(follower config, scenario or None, leader, CascadeSystem) for the chosen scenario."""
    fol = next(f for f in case.followers if f.id == args.follower)
    scen = None
    if args.scenario == "A":
        leader = ManoeuvringLeader.random(case.leader.p0, case.leader.velocity, args.zeta, seed=args.seed)
    else:
        make = SCENARIOS[args.scenario]
        scen = make(args.world_seed) if args.scenario in ("B1", "B1T") else make()
        leader = scen.leader
        if leader.accel_bound > args.zeta:
            raise ValueError(f"route acceleration {leader.accel_bound:.3f} exceeds the design bound zeta {args.zeta}")
    return fol, scen, leader, CascadeSystem.from_case_study(case, fol, leader=leader)


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.out is None:
        args.out = f"gap5_f{args.follower}" if args.scenario == "A" else f"{args.scenario.lower()}_f{args.follower}"

    case = load_case_study()
    fol, scen, leader, system = setup(args, case)
    out = ROOT / "results" / "phase2" / args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.world_only:
        if scen is None:
            raise ValueError("--world-only needs a B scenario")
        t, paths = nominal_paths(leader, offsets=(system.h_i - np.asarray(fol.delta, float),), T=args.T, dt=0.01)
        vis = GeometricVisibility(scen.world, np.deg2rad(args.fov_h_deg), np.deg2rad(args.fov_v_deg), MARKER_RADIUS)
        v = np.array([vis.visible(tt, p_j=a, R_j=np.eye(3), q_i=b + system.h_i)
                      for tt, a, b in zip(t, paths[1], paths[0])])
        gaps = hidden_intervals(t, v)
        print(f"{scen.name} f{args.follower} nominal: {len(gaps)} gaps, lengths "
              f"{np.round([b - a for a, b in gaps], 2)}, min clearance {scen.world.clearance(paths[1]).min():.2f} m")
        world_figure(scen, paths[0], paths[1], ~v, args, out / "world_nominal.png")
        print(f"saved {(out / 'world_nominal.png').relative_to(ROOT)}")
        return 0

    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))      # start in formation, level
    methods = [m.strip() for m in args.methods.split(",")]
    runs, tau_c = {}, None
    for m in methods:
        ctrl, est, uwb, vis, tau_c = build(args, m, case, fol, scen)
        t0 = time.time()
        runs[m] = simulate_phase2(system, ctrl, est, vis, uwb, x0, args.T, args.h, camera=make_camera(args, case, fol))
        runs[m].save(out / f"{m}.npz")
        print(f"  {m}: {time.time() - t0:.0f} s", flush=True)
    ref = runs.get("always")
    pos = {m: follower_positions(system, tr) for m, tr in runs.items()}
    rows = []
    for m, tr in runs.items():
        clr = scen.world.clearance(pos[m]) if scen is not None else None
        rows.append({"method": m, **{k: round(float(v), 4) for k, v in summarise(tr, ref, clr).items()}})
    keys = list(rows[0].keys()) + [k for r in rows for k in r if k not in rows[0]]
    keys = list(dict.fromkeys(keys))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = [f"follower {args.follower}, {vars(args)}", f"tau_c = {tau_c:.2f} s", ""]
    lines += [" | ".join(f"{k}={r.get(k, '')}" for k in keys) for r in rows]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    figure(runs, args, out / "errors.png")
    if scen is not None and "ours" in runs:
        p_lead = np.array([leader.state(t)[0] for t in runs["ours"].t])
        world_figure(scen, p_lead, pos["ours"], ~runs["ours"].visible, args, out / "world.png")
    print(f"saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
