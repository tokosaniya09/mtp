"""Phase 2 closed loop: plant (1) + switched estimator (note 2 §5) + cascade controller, with intermittent visibility
and UWB (D44, D45, D48, D50, D51).

Same plant, controller and state layout as `sim/cascade.py` (Phase 1), so with full visibility and the base
observer it reproduces Phase 1 exactly (tested). What changes:
- [Ours] the estimator slots x[18:25] are driven by `SwitchedEstimator` (base observer while visible, two-stage
  estimator while hidden) instead of the base observer alone;
- [Ours] the controller gets delta = [e, v_hat] while visible (paper) and [e_hat, v_hat] while hidden;
- [Eng] discrete events between RK4 steps: visibility (paper draft eq. (7)) from a visibility model, handovers,
  UWB samples (eqs. (8)-(9)) at the sensor rate, held between samples; in scenario B a sample is flagged
  non-line-of-sight when the visibility model reports the direct path obstructed (D52 (4));
- [Eng] camera: exact e and e_dot while visible (D15 "exact"), as in Phase 1;
- [Eng] D72: an estimator with `after_uwb` (Kalman baseline) applies each UWB sample to its state right away.

Plant-agnostic pieces (controller, estimator, sensor models) are passed in; this module only wires them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vsfc.controllers.cascade import CascadeController
from vsfc.dynamics import E3, quadrotor_derivatives
from vsfc.sim.cascade import CascadeSystem
from vsfc.sim.integrators import rk4_step
from vsfc.switched_estimator import SwitchedEstimator
from vsfc.uwb import UWBSensor


@dataclass
class Phase2Trajectory:
    t: np.ndarray          # (K+1,) s
    e: np.ndarray          # (K+1, 3) true feature error
    v_ij: np.ndarray       # (K+1, 3) true relative velocity, m/s
    e_hat: np.ndarray      # (K+1, 3)
    v_hat: np.ndarray      # (K+1, 3) m/s
    zeta_hat: np.ndarray   # (K+1,)
    visible: np.ndarray    # (K+1,) bool, visibility used during the step that starts at t
    mu: np.ndarray         # (K,) x 3, N
    x_star: float
    a_hat: np.ndarray | None = None     # (K+1, 3) leader-acceleration estimate, m/s^2 (C1 only, D63)
    omega_b: np.ndarray | None = None   # (K+1, 3) body angular rate, rad/s (smoothness check, D57)
    f_T: np.ndarray | None = None       # (K,) thrust command, N
    u: np.ndarray | None = None         # (K, 3) torque command, N m

    @property
    def formation_error(self) -> np.ndarray:
        """||x* e|| (m): distance of the follower's marker view from its slot (paper Fig. 9 quantity, norm)."""
        return self.x_star * np.linalg.norm(self.e, axis=1)

    @property
    def est_pos_error(self) -> np.ndarray:
        """||x* (e - e_hat)|| (m)."""
        return self.x_star * np.linalg.norm(self.e - self.e_hat, axis=1)

    @property
    def est_vel_error(self) -> np.ndarray:
        """||v_ij - v_hat|| (m/s)."""
        return np.linalg.norm(self.v_ij - self.v_hat, axis=1)

    def save(self, path) -> None:
        extra = {k: getattr(self, k) for k in ("omega_b", "f_T", "u") if getattr(self, k) is not None}
        np.savez_compressed(path, t=self.t, e=self.e, v_ij=self.v_ij, e_hat=self.e_hat, v_hat=self.v_hat,
                            zeta_hat=self.zeta_hat, visible=self.visible, mu=self.mu, x_star=self.x_star, **extra)


def simulate_phase2(system: CascadeSystem, controller: CascadeController, estimator: SwitchedEstimator,
                    visibility, uwb: UWBSensor | None, x0: np.ndarray, T: float, h: float) -> Phase2Trajectory:
    """RK4 with step h; controller, visibility, handovers and UWB sampling evaluated between steps (ZOH).

    system: plant, leader and geometry (`CascadeSystem`; its own observer is not used); visibility: object with
    visible(t, p_j, R_j, q_i); uwb: sensor or None (no UWB: hidden modes then fall back to prediction)."""
    K = int(round(T / h))
    t = h * np.arange(K + 1)
    every = max(1, int(round(1.0 / (uwb.rate_hz * h)))) if uwb is not None else 0
    x = np.asarray(x0, float).copy()
    n_z = getattr(estimator, "n_states", 7)                        # 13 with C1 (D63): extra slots start at zero
    if n_z > 7:
        x = np.concatenate([x, np.zeros(n_z - 7)])
    sl = slice(18, 18 + n_z)
    E, V, Z, VIS, MU = (np.empty((K + 1, 3)), np.empty((K + 1, 3)), np.empty((K + 1, n_z)),
                        np.empty(K + 1, bool), np.empty((K, 3)))
    W, FT, U = np.empty((K + 1, 3)), np.empty(K), np.empty((K, 3))
    x_star, s_star = system.x_star, system.s_star
    obstructed = getattr(visibility, "obstructed", None)            # scenario B only (D52 (4)): UWB direct path
    for i in range(K + 1):
        e, v_ij = system.relative(t[i], x)
        p_i = system.leader.state(t[i])[0]
        R_j = x[6:15].reshape(3, 3)
        vis = bool(visibility.visible(t[i], p_j=x[0:3], R_j=R_j, q_i=p_i + system.h_i))
        if n_z == 7:
            x[sl] = estimator.begin_step(t[i], vis, x[sl], e if vis else None)
        else:
            x[sl] = estimator.begin_step(t[i], vis, x[sl], e if vis else None, v_ij / x_star if vis else None)
        E[i], V[i], Z[i], VIS[i], W[i] = e, v_ij, x[sl], vis, x[15:18]
        if i == K:
            break
        if every and i % every == 0:
            nlos = bool(obstructed(x[0:3], p_i + system.h_i)) if obstructed is not None else False
            d, b = uwb.measure(x_star * (e + s_star), R_j, nlos=nlos)  # r = {}^v q_ij = x* s (eq. (2), footnote 1)
            estimator.uwb_sample(d, b, R_j)
            after = getattr(estimator, "after_uwb", None)              # Kalman baseline (D72): discrete update
            if after is not None:
                x[sl] = after(x[sl])
        theta, omega = system.attitude(x)
        c = controller.step(estimator.delta(x[sl], e if vis else None), theta, omega)
        MU[i], FT[i], U[i] = c.mu, c.f_T, c.u

        def f(tt, xx, c=c, vis=vis):
            plant = quadrotor_derivatives(xx[:18], c.f_T, c.u, system.params)
            thrust = c.f_T * (xx[6:15].reshape(3, 3) @ E3)             # physical thrust vector (observer "actual")
            if vis:
                ee, vv = system.relative(tt, xx)
                z_dot = estimator.derivatives(tt, xx[sl], ee, vv / x_star, thrust)
            else:
                z_dot = estimator.derivatives(tt, xx[sl], None, None, thrust)
            return np.concatenate([plant, z_dot])

        x = rk4_step(f, t[i], x, h, system.post_step)
    return Phase2Trajectory(t=t, e=E, v_ij=V, e_hat=Z[:, 0:3], v_hat=Z[:, 3:6], zeta_hat=Z[:, 6], visible=VIS,
                            mu=MU, x_star=x_star, omega_b=W, f_T=FT, u=U, a_hat=_a_hat(estimator, Z, n_z))


def _a_hat(estimator, Z: np.ndarray, n_z: int) -> np.ndarray | None:
    """Leader-acceleration estimate from the recorded estimator states: C1 slots 7:10 (D63), or where the
    estimator says (`a_slice`, Kalman baseline D72; None if it has none)."""
    if hasattr(estimator, "a_slice"):
        sl = estimator.a_slice
        return None if sl is None else Z[:, sl]
    return Z[:, 7:10] if n_z > 7 else None
