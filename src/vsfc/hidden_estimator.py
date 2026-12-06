"""Two-stage estimator while the leader is hidden (D45, D48); maths note 2 §3, eqs. (N2.2)-(N2.8).

[Ours] Same state layout as the base observer (src/vsfc/observer.py): z = [e_hat (3), v_hat (3), zeta_hat (1)],
so the estimator can take over the observer's slots when the leader disappears. With r_hat = x* (e_hat + s*)
(paper draft footnote 1, r = x* s):

Stage 1 (0 <= tau < tau_c), pure prediction, leader assumed to keep its velocity (N2.2):
    e_hat_dot = v_hat / x*
    v_hat_dot = -g e3 + R_j f_Tj e3 / m_j          (= -a_j, the follower's own acceleration, known)
Stage 2 (tau >= tau_c), correction with the UWB position measurement z (N2.1), (N2.4):
    y         = z - x* (e_hat + s*)                 innovation, m
    e_hat_dot = v_hat / x* + (L1 / x*) y,  L1 = 2 omega
    v_hat_dot = -g e3 + R_j f_Tj e3 / m_j + L2 y,  L2 = omega^2
Both stages: zeta_hat_dot = 0 (adaptive gain frozen during gaps, note 1 §7).

Error dynamics (r_tilde = x* e_tilde): stage 1 r_tilde_dot = v_tilde, v_tilde_dot = a_i; stage 2
r_tilde_dot = -L1 (r_tilde + w) + v_tilde, v_tilde_dot = a_i - L2 (r_tilde + w), w = z - r (Lemma 1).
Worst-case gains (note 2 table, corrected by E30): a -> r 1/omega^2 (1/(s+w)^2), w -> r 1.27,
a -> v 2/omega ((s+2w)/(s+w)^2, impulse response e^(-wt)(1 + wt)), w -> v 0.736 omega (w^2 s/(s+w)^2).

Units: e dimensionless (feature), v m/s, z and y m, omega 1/s, tau_c s. Plant-agnostic (working rule 10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq

from vsfc.dynamics import E3
from vsfc.observer import unpack_observer_state

GAIN_W_TO_R = 1.2707     # integral of |impulse response| of (2 w s + w^2)/(s + w)^2, any w (note 2 §3.2)
GAIN_A_TO_V = 2.0        # times 1/w: integral of e^(-wt)(1 + wt) (E30; note 2 had 0.736)
GAIN_W_TO_V = 0.7358     # = 2/e, times w: integral of |w^2 (1 - wt) e^(-wt)|


def ball_bounds(omega: float, zeta: float, w_bar: float) -> tuple[float, float]:
    """(N2.5), corrected (E30): worst-case per-axis (B_r m, B_v m/s) of stage 2 after its transient,
    B_r = zeta/omega^2 + 1.27 w_bar, B_v = 2 zeta/omega + 0.736 omega w_bar."""
    return (zeta / omega ** 2 + GAIN_W_TO_R * w_bar,
            GAIN_A_TO_V * zeta / omega + GAIN_W_TO_V * omega * w_bar)


def switch_time(omega: float, zeta: float, w_bar: float) -> float:
    """(N2.6): tau_c = sqrt(2 B_r / zeta); infinite (never switch) if zeta = 0 (prediction is then exact).
    Worst-case rule; kept for the theorem's bound and as the comparison in the tau_c sweep (D54)."""
    if zeta <= 0.0:
        return float("inf")
    return float(np.sqrt(2.0 * ball_bounds(omega, zeta, w_bar)[0] / zeta))


NOISE_BANDWIDTH = 1.25   # integral of h(t)^2 / omega for h = impulse response of (2 w s + w^2)/(s + w)^2 (note 2 §3.4)


def noise_floor_rms(omega: float, sigma_w: float, T_s: float) -> float:
    """(N2.7): per-axis RMS stage-2 position error from white UWB noise of per-axis std sigma_w (m), sampled every
    T_s (s) and held: sigma_w sqrt(1.25 omega T_s) (valid for omega T_s << 1)."""
    return float(sigma_w * np.sqrt(NOISE_BANDWIDTH * omega * T_s))


def switch_time_typical(omega: float, zeta: float, sigma_w: float, T_s: float) -> float:
    """(N2.8), D55 [Ours]: tau_c = sqrt(2 N / zeta), N = noise_floor_rms (N2.7).

    The acceleration term zeta/omega^2 of (N2.5) is left out because, from the same start, stage 2's response to the
    leader's acceleration never exceeds prediction's (kernel t e^(-omega t) <= t, note 2 §3.4); the only cost of
    switching is the noise. Infinite if zeta = 0."""
    if zeta <= 0.0:
        return float("inf")
    return float(np.sqrt(2.0 * noise_floor_rms(omega, sigma_w, T_s) / zeta))


@dataclass(frozen=True)
class TwoStageHiddenEstimator:
    """x_star m; s_star (3,); m_j kg; g m/s^2; omega 1/s (stage-2 speed); tau_c s (switch time)."""

    x_star: float
    s_star: np.ndarray
    m_j: float
    g: float
    omega: float
    tau_c: float

    @property
    def gains(self) -> tuple[float, float]:
        return 2.0 * self.omega, self.omega ** 2

    def stage(self, tau: float) -> int:
        """1 (prediction) or 2 (correction), tau = time since the leader was lost."""
        return 1 if tau < self.tau_c else 2

    def derivatives(self, z: np.ndarray, tau: float, thrust_vec: np.ndarray,
                    z_meas: np.ndarray | None) -> np.ndarray:
        """Time derivative of z = [e_hat, v_hat, zeta_hat] (7,).

        tau: time since the start of the hidden interval, s; thrust_vec: physical R_j f_Tj e3, (3,) N;
        z_meas: latest (held) UWB position measurement (N2.1), (3,) m, or None (no sample yet -> stage 1)."""
        e_hat, v_hat, _ = unpack_observer_state(z)
        e_hat_dot = v_hat / self.x_star
        v_hat_dot = -self.g * E3 + np.asarray(thrust_vec, float) / self.m_j
        if self.stage(tau) == 2 and z_meas is not None:
            L1, L2 = self.gains
            y = np.asarray(z_meas, float) - self.x_star * (e_hat + self.s_star)
            e_hat_dot = e_hat_dot + (L1 / self.x_star) * y
            v_hat_dot = v_hat_dot + L2 * y
        return np.concatenate([e_hat_dot, v_hat_dot, [0.0]])


# ---- option C1 (D63): leader-acceleration model, maths note 4 §3-§5, eqs. (N4.2)-(N4.3) [Ours] -------------------

def third_order_gains(omega: float, omega_a: float) -> tuple[float, float, float]:
    """(L1, L2, L3) with s^3 + L1 s^2 + L2 s + L3 = (s + omega)^2 (s + omega_a)."""
    return 2 * omega + omega_a, omega ** 2 + 2 * omega * omega_a, omega ** 2 * omega_a


def third_order_noise_rms(omega: float, omega_a: float, sigma_w: float, T_s: float) -> tuple[float, float]:
    """Per-axis RMS (position m, velocity m/s) of the (N4.3) error from white UWB noise of per-axis std sigma_w (m),
    sampled every T_s and held (omega T_s << 1, as (N2.7)); exact integrals of h^2 from the Lyapunov equation."""
    L1, L2, L3 = third_order_gains(omega, omega_a)
    A = np.array([[-L1, 1.0, 0.0], [-L2, 0.0, 1.0], [-L3, 0.0, 0.0]])     # error state (r, v, a), input w
    B = -np.array([[L1], [L2], [L3]])
    P = solve_continuous_lyapunov(A, -B @ B.T)
    return float(sigma_w * np.sqrt(T_s * P[0, 0])), float(sigma_w * np.sqrt(T_s * P[1, 1]))


def switch_time_jerk(omega: float, omega_a: float, J: float, sigma_w: float, T_s: float) -> float:
    """Note 4 §5, K-f [Ours]: stage 1 with the acceleration held drifts by J tau^3 / 6 from an exact start; switch
    where that equals the (N4.3) position noise floor: tau_c = (6 N_3 / J)^(1/3). Infinite if J = 0."""
    if J <= 0.0:
        return float("inf")
    return float((6.0 * third_order_noise_rms(omega, omega_a, sigma_w, T_s)[0] / J) ** (1.0 / 3.0))


def switch_time_start_error(omega: float, omega_a: float, J: float, sigma_w: float, T_s: float,
                            sigma_v0: float, sigma_a0: float) -> float:
    """Note 8 §7, (N8.4) [Ours]: the jerk rule with an inexact start. Stage 1 from a start with velocity error
    sigma_v0 (m/s) and acceleration error sigma_a0 (m/s^2) drifts by sigma_v0 tau + sigma_a0 tau^2 / 2 + J tau^3 / 6;
    switch where that equals the (N4.3) noise floor N_3. sigma_v0 = sigma_a0 = 0 gives `switch_time_jerk`.
    Returns 0 if the start errors alone exceed N_3 at once (never, for positive N_3); inf if all terms are zero."""
    N3 = third_order_noise_rms(omega, omega_a, sigma_w, T_s)[0]
    if J <= 0.0 and sigma_v0 <= 0.0 and sigma_a0 <= 0.0:
        return float("inf")
    drift = lambda tau: sigma_v0 * tau + sigma_a0 * tau ** 2 / 2.0 + J * tau ** 3 / 6.0 - N3
    hi = 1.0
    while drift(hi) < 0.0:
        hi *= 2.0
    return float(brentq(drift, 0.0, hi, xtol=1e-9))


@dataclass(frozen=True)
class AccelHiddenEstimator:
    """Two-stage hidden estimator with a leader-acceleration state (note 4, C1).

    State z (10,) = [e_hat (3), v_hat (3), zeta_hat (1), a_hat (3)]: the base observer's slots plus a_hat (m/s^2).
    Stage 1 (0 <= tau < tau_c), prediction with the acceleration estimate, faded at rate lam (N4.2):
        e_hat_dot = v_hat / x*,  v_hat_dot = a_hat - a_j,  a_hat_dot = -lam a_hat
    Stage 2 (tau >= tau_c), third-order observer on z (N4.3), poles (s + omega)^2 (s + omega_a):
        y = z - x* (e_hat + s*);  e_hat_dot = v_hat / x* + (L1 / x*) y,  v_hat_dot = a_hat - a_j + L2 y,
        a_hat_dot = L3 y
    -a_j = -g e3 + R_j f_Tj e3 / m_j (follower's own acceleration, as TwoStageHiddenEstimator); zeta_hat frozen.
    x_star m; s_star (3,); m_j kg; g m/s^2; omega, omega_a, lam 1/s; tau_c s."""

    x_star: float
    s_star: np.ndarray
    m_j: float
    g: float
    omega: float
    omega_a: float
    lam: float
    tau_c: float

    @property
    def gains(self) -> tuple[float, float, float]:
        return third_order_gains(self.omega, self.omega_a)

    def stage(self, tau: float) -> int:
        return 1 if tau < self.tau_c else 2

    def derivatives(self, z: np.ndarray, tau: float, thrust_vec: np.ndarray,
                    z_meas: np.ndarray | None) -> np.ndarray:
        """Time derivative of z (10,); arguments as TwoStageHiddenEstimator.derivatives."""
        e_hat, v_hat, a_hat = z[0:3], z[3:6], z[7:10]
        e_hat_dot = v_hat / self.x_star
        v_hat_dot = a_hat - self.g * E3 + np.asarray(thrust_vec, float) / self.m_j
        if self.stage(tau) == 2 and z_meas is not None:
            L1, L2, L3 = self.gains
            y = np.asarray(z_meas, float) - self.x_star * (e_hat + self.s_star)
            return np.concatenate([e_hat_dot + (L1 / self.x_star) * y, v_hat_dot + L2 * y, [0.0], L3 * y])
        return np.concatenate([e_hat_dot, v_hat_dot, [0.0], -self.lam * a_hat])
