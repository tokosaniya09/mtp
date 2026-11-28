"""Tests for the Phase 2 closed loop (src/vsfc/sim/phase2.py).

Like tests/test_cascade.py, the policies are the LQR-limit tanh policies of both loops, so the tests do not depend
on trained weight files (the run script uses the learned weights).
"""

import numpy as np
import pytest
from scipy.linalg import solve_continuous_are

from vsfc.config import load_case_study
from vsfc.controllers.cascade import CascadeController
from vsfc.controllers.thrust_mapping import ReferenceGenerator
from vsfc.hidden_estimator import TwoStageHiddenEstimator, switch_time
from vsfc.observer import AdaptiveVelocityObserver
from vsfc.sim.cascade import CascadeSystem, simulate_cascade
from vsfc.sim.inner_loop import lqr_reference_inner
from vsfc.sim.leaders import ManoeuvringLeader
from vsfc.sim.phase2 import simulate_phase2
from vsfc.sim.visibility import AlwaysVisible, GapSchedule
from vsfc.switched_estimator import SwitchedEstimator
from vsfc.uwb import UWBSensor


@pytest.fixture(scope="module")
def case():
    return load_case_study()


@pytest.fixture(scope="module")
def fol(case):
    return next(f for f in case.followers if f.id == 2)


def controller(case, fol, h):
    A = np.zeros((6, 6)); A[:3, 3:] = np.eye(3) / fol.x_star
    B = np.zeros((6, 3)); B[3:] = np.eye(3) / fol.mass
    Ko = np.linalg.solve(fol.R, B.T @ solve_continuous_are(A, B, fol.Q, fol.R))
    _, Ki = lqr_reference_inner(fol)
    return CascadeController(lambda d: -fol.beta * np.tanh(Ko @ d / fol.beta),
                             lambda xe: -fol.gamma * np.tanh(Ki @ xe / fol.gamma),
                             ReferenceGenerator.from_case_study(case, fol, dt=h))


def estimator(case, fol, hidden_mode="two_stage", zeta=0.2, omega=1.0):
    hid = TwoStageHiddenEstimator(fol.x_star, fol.s_star, fol.mass, case.g, omega=omega,
                                  tau_c=switch_time(omega, zeta, 0.47))
    return SwitchedEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), hid, fol.s_star,
                             hidden_mode=hidden_mode)


def test_full_visibility_reproduces_phase1_exactly(case, fol):
    h, T = 1e-3, 2.0
    sysm = CascadeSystem.from_case_study(case, fol)
    x0 = sysm.initial_state([0.3, -0.2, 0.1], [0.2, 0.1, -0.1], [0.05, -0.1, 0.174])
    ref = simulate_cascade(sysm, controller(case, fol, h), x0, T, h)
    uwb = UWBSensor(range_sigma=0.0, dir_sigma=0.0, bias=np.deg2rad([0.0, 0.0, 4.0]))
    new = simulate_phase2(sysm, controller(case, fol, h), est := estimator(case, fol), AlwaysVisible(), uwb, x0, T, h)
    np.testing.assert_allclose(new.e, ref.e, atol=1e-12)
    np.testing.assert_allclose(new.v_hat, ref.v_hat, atol=1e-12)
    np.testing.assert_allclose(new.mu, ref.mu, atol=1e-12)
    # meanwhile the calibrator has learned the (perpendicular part of the) bias from the camera
    assert est.calibrator.n == 40
    assert np.rad2deg(np.linalg.norm(est.calibrator.estimate)) > 2.0


@pytest.fixture(scope="module")
def gap_runs(case, fol):
    """Closed loop, gently manoeuvring leader (zeta = 0.2), visible 5 s, hidden 6 s, visible 3 s; noisy UWB
    (range 0.1 m, direction 5 deg, bias 5 deg about body z). Start in formation."""
    h, T = 2e-3, 14.0
    leader = ManoeuvringLeader.random([2.5, -1.0, 0.0], [0.4, 0.5, 0.4], 0.2, seed=11)
    sysm = CascadeSystem.from_case_study(case, fol, leader=leader)
    x0 = sysm.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    out = {}
    for mode in ("two_stage", "predict", "frozen", "always_visible"):
        uwb = UWBSensor(range_sigma=0.1, dir_sigma=np.deg2rad(5.0), bias=np.deg2rad([0.0, 0.0, 5.0]), seed=1)
        vis = AlwaysVisible() if mode == "always_visible" else GapSchedule(5.0, 6.0, 3.0, 1)
        est = estimator(case, fol, "two_stage" if mode == "always_visible" else mode)
        out[mode] = simulate_phase2(sysm, controller(case, fol, h), est, vis, uwb, x0, T, h)
    return out


def test_gap_report(gap_runs):
    for mode, tr in gap_runs.items():
        gap = (tr.t >= 5.0) & (tr.t < 11.0)
        print(f"{mode:9s} est max {tr.est_pos_error[gap].max():.3f} m, form max {tr.formation_error.max():.3f} m, "
              f"est at gap end {tr.est_pos_error[gap][-1]:.3f} m")


def _gap(tr):
    return (tr.t >= 5.0) & (tr.t < 11.0)


def test_ours_estimate_stays_small_through_the_gap(gap_runs):
    ours = gap_runs["two_stage"]
    g = _gap(ours)
    assert ours.est_pos_error[g].max() < 0.6
    assert ours.est_pos_error[g][-1] < 0.3                     # stage 2 has pulled the estimate back
    for other in ("predict", "frozen"):
        assert ours.est_pos_error[g].max() < 0.5 * gap_runs[other].est_pos_error[_gap(gap_runs[other])].max()


def test_ours_adds_little_formation_error_over_full_visibility(gap_runs):
    ref = gap_runs["always_visible"].formation_error.max()
    extra = {m: gap_runs[m].formation_error.max() - ref for m in ("two_stage", "predict", "frozen")}
    print("extra formation error over full visibility:", {k: round(v, 3) for k, v in extra.items()})
    # Measured 2026-11-27: full visibility 0.62 m; extra: ours 0.55 m, frozen 1.27 m, predict 1.55 m. Ours' extra is
    # mostly the velocity estimate (<= 0.3 m/s in the gap) times the soft controller's ~5 m per m/s (note 3 §3.3).
    assert extra["two_stage"] < 0.7
    assert extra["two_stage"] < 0.5 * min(extra["predict"], extra["frozen"])


def test_recorded_rates_and_commands_and_smoothness(gap_runs, case, fol):
    # D57: body rates (state slice), thrust and torque commands are recorded; smoothness metrics over the gap
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_phase2 import smoothness

    ours, ref = gap_runs["two_stage"], gap_runs["always_visible"]
    K = len(ours.t) - 1
    assert ours.omega_b.shape == (K + 1, 3) and ours.u.shape == (K, 3) and ours.f_T.shape == (K,)
    np.testing.assert_allclose(ours.omega_b[0], 0.0, atol=1e-12)              # x0 starts at rest
    assert np.all(ours.f_T > 0.5 * fol.mass * case.g)                         # roughly hover thrust
    hidden = ~ours.visible
    m = smoothness(ours, ref, hidden)
    assert set(m) == {f"{k}{s}" for k in ("mu_rate_rms_hidden", "body_rate_rms_hidden", "torque_rms_hidden")
                      for s in ("", "_ref")}
    assert all(np.isfinite(v) and v >= 0.0 for v in m.values())
    same = smoothness(ref, ref, hidden)                                       # same run -> identical columns
    for k in ("mu_rate_rms_hidden", "body_rate_rms_hidden", "torque_rms_hidden"):
        assert same[k] == same[k + "_ref"]
    print({k: round(v, 5) for k, v in m.items()})
