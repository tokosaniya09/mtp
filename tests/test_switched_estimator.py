"""Tests for the switched estimator (src/vsfc/switched_estimator.py), note 2 §5.1.

Unit tests of the handovers, plus an open-loop validation on the true relative dynamics (paper eq. (5)) with a
gently manoeuvring leader (D50), a 20 s gap and a biased UWB direction.
"""

import numpy as np
import pytest

from vsfc.config import load_case_study
from vsfc.dynamics import E3
from vsfc.hidden_estimator import TwoStageHiddenEstimator, switch_time
from vsfc.observer import AdaptiveVelocityObserver, pack_observer_state
from vsfc.sim.integrators import rk4_step
from vsfc.sim.leaders import ManoeuvringLeader
from vsfc.switched_estimator import SwitchedEstimator
from vsfc.uwb import UWBSensor

H = 2e-3                     # [Eng] test step (as the observer tests)
ZETA, OMEGA = 0.2, 1.0       # D50 gentle leader; note 3: small omega for the velocity estimate


@pytest.fixture(scope="module")
def parts():
    cs = load_case_study()
    fol = cs.followers[0]                     # follower 2
    return cs, fol


def make(parts, hidden_mode="two_stage", calibrate=True, w_bar=0.47):
    cs, fol = parts
    obs = AdaptiveVelocityObserver.from_config(fol, cs.g)
    hid = TwoStageHiddenEstimator(fol.x_star, fol.s_star, fol.mass, cs.g, omega=OMEGA,
                                  tau_c=switch_time(OMEGA, ZETA, w_bar))
    return SwitchedEstimator(obs, hid, fol.s_star, hidden_mode=hidden_mode, calibrate=calibrate)


# ---------- handovers ----------

def test_visible_mode_is_the_base_observer(parts):
    cs, fol = parts
    est = make(parts)
    z = pack_observer_state([0.1, 0.0, -0.1], [0.2, 0.1, 0.0], 0.3)
    e, e_dot, thrust = np.array([0.12, 0.01, -0.08]), np.array([0.05, 0.0, 0.01]), fol.mass * cs.g * E3
    z = est.begin_step(0.0, True, z, e)
    np.testing.assert_allclose(est.derivatives(0.0, z, e, e_dot, thrust),
                               est.observer.derivatives(z, e, e_dot, thrust))
    np.testing.assert_allclose(est.delta(z, e), np.concatenate([e, z[3:6]]))


def test_losing_and_regaining_the_leader(parts):
    cs, fol = parts
    est = make(parts)
    z0 = pack_observer_state([0.1, 0.0, -0.1], [0.2, 0.1, 0.0], 0.3)
    e_seen = np.array([0.15, 0.02, -0.05])
    z = est.begin_step(1.0, True, z0, e_seen)
    z = est.begin_step(1.002, False, z, None)                              # lost
    np.testing.assert_allclose(z[0:3], e_seen)                             # e_hat <- last camera value
    np.testing.assert_allclose(z[3:7], z0[3:7])                            # v_hat, zeta_hat kept
    thrust = fol.mass * cs.g * E3
    zd = est.derivatives(1.5, z, None, None, thrust)
    assert zd[6] == 0.0                                                    # zeta_hat frozen
    np.testing.assert_allclose(zd, est.hidden.derivatives(z, 0.498, thrust, None))   # stage 1, no sample yet
    np.testing.assert_allclose(est.delta(z, None), z[0:6])                 # controller gets e_hat
    e_back = np.array([0.3, -0.1, 0.0])
    z = est.begin_step(9.0, True, z, e_back)                               # regained
    np.testing.assert_allclose(z[0:3], e_back)


def test_calibrator_learns_only_while_visible(parts):
    est = make(parts)
    z = pack_observer_state(np.zeros(3), np.zeros(3), 0.0)
    b = np.array([1.0, 0.3, 0.2]); b /= np.linalg.norm(b)
    est.begin_step(0.0, True, z, np.zeros(3))
    est.uwb_sample(4.2, b, np.eye(3))
    assert est.calibrator.n == 1 and est.z_meas is not None
    est.begin_step(0.1, False, z, None)
    assert est.z_meas is None                                               # gap starts without old samples
    est.uwb_sample(4.2, b, np.eye(3))
    assert est.calibrator.n == 1                                            # no learning while hidden
    np.testing.assert_allclose(np.linalg.norm(est.z_meas), 4.2)


def test_unknown_hidden_mode_rejected(parts):
    with pytest.raises(ValueError):
        make(parts, hidden_mode="magic")


# ---------- open-loop validation ----------

def run_gap(parts, est, t_lost=8.0, t_back=28.0, T=34.0, bias_deg=5.0, seed=7):
    """True relative motion of eq. (5) with the follower holding its velocity (thrust = m g e3), leader manoeuvring
    with |a| <= ZETA. Camera exact while visible (D15 exact e_dot); UWB noise-free with a constant body-frame bias.
    Returns t, position error |r_tilde| (m), velocity error |v_tilde| (m/s)."""
    cs, fol = parts
    leader = ManoeuvringLeader.random([0, 0, 0], [0.4, 0.5, 0.4], ZETA, seed=seed)
    uwb = UWBSensor(range_sigma=0.0, dir_sigma=0.0, bias=np.deg2rad([0.0, 0.0, bias_deg]))
    x_star, s_star = fol.x_star, fol.s_star
    thrust = fol.mass * cs.g * E3
    r, v = x_star * s_star.copy(), leader.state(0.0)[1] - leader.v0       # follower moves with the mean velocity
    z = pack_observer_state(r / x_star - s_star, np.zeros(3), 0.0)
    n, every = int(round(T / H)), int(round(0.05 / H))                     # UWB at 20 Hz
    ts, er, ev = [], [], []
    for k in range(n):
        t = k * H
        vis = not (t_lost <= t < t_back)
        e = r / x_star - s_star
        z = est.begin_step(t, vis, z, e if vis else None)
        if k % every == 0:
            est.uwb_sample(*uwb.measure(r, np.eye(3)), np.eye(3))
        def f(tt, xx):
            rr, vv, zz = xx[:3], xx[3:6], xx[6:]
            ee, ed = (rr / x_star - s_star, vv / x_star) if vis else (None, None)
            return np.concatenate([vv, leader.state(tt)[2], est.derivatives(tt, zz, ee, ed, thrust)])
        x = rk4_step(f, t, np.concatenate([r, v, z]), H)
        r, v, z = x[:3], x[3:6], x[6:]
        ts.append(t + H); er.append(np.linalg.norm(r - x_star * (z[:3] + s_star))); ev.append(np.linalg.norm(v - z[3:6]))
    return np.array(ts), np.array(er), np.array(ev)


@pytest.fixture(scope="module")
def runs(parts):
    return {name: run_gap(parts, make(parts, **kw)) for name, kw in
            {"ours": {}, "no_calib": {"calibrate": False}, "predict": {"hidden_mode": "predict"},
             "frozen": {"hidden_mode": "frozen"}}.items()}


def _window(run, t0, t1):
    t, er, ev = run
    m = (t >= t0) & (t < t1)
    return er[m], ev[m]


def test_report_numbers(runs):
    # printed with -s. Measured 2026-11-26 (seed 7): ours gap max 0.251 m, late mean 0.056 m; no_calib 0.435 / 0.390;
    # predict 2.738 / 2.317; frozen 0.908 / 0.309; velocity error 1 s before the end 0.076 m/s for all.
    for name, run in runs.items():
        gap, _ = _window(run, 8.0, 28.0)
        late, _ = _window(run, 18.0, 28.0)
        _, v_end = _window(run, 33.0, 34.0)
        print(f"{name:9s} gap max {gap.max():.3f} m, late mean {late.mean():.3f} m, v error at end {v_end.max():.3f}")


def test_ours_stays_bounded_through_a_20_s_gap(runs):
    gap, _ = _window(runs["ours"], 8.0, 28.0)
    late, _ = _window(runs["ours"], 18.0, 28.0)
    assert gap.max() < 0.4            # stage-1 drift (<= zeta tau_c^2 / 2 = 0.8 m worst case) plus lag
    assert late.mean() < 0.1          # stage 2: noise-free, calibrated -> only the lag behind the leader's pushes


def test_without_calibration_the_bias_shows_up_as_distance_times_angle(runs):
    late, _ = _window(runs["no_calib"], 18.0, 28.0)
    expected = np.linalg.norm([4.0, 1.0, 1.0]) * np.tan(np.deg2rad(5.0))         # Lemma 1: |r| theta = 0.37 m
    assert late.mean() == pytest.approx(expected, abs=0.08)


def test_prediction_alone_drifts_far_more(runs):
    gap_p, _ = _window(runs["predict"], 8.0, 28.0)
    gap_o, _ = _window(runs["ours"], 8.0, 28.0)
    assert gap_p.max() > 5 * gap_o.max()


def test_reacquisition_resets_position_and_velocity_recovers(runs):
    t, er, ev = runs["ours"]
    k = np.searchsorted(t, 28.0 + H)
    assert er[k] < 1e-3                                 # e_hat <- camera value
    _, v_end = _window(runs["ours"], 33.0, 34.0)
    assert v_end.max() < 0.15                           # base observer has pulled v_hat back (ball zeta / lambda)
