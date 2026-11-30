"""Leader-acceleration filter while the leader is visible (option C1, D63); maths note 4 §2, eq. (N4.1).

[Ours] Runs next to the base observer (paper eq. (6)) and does not feed the controller; its estimate a_hat is used
only when the leader is lost (note 4 §3-§5). With the camera relative velocity v_m = x* e_dot (D15) and the
follower's own acceleration (thrust and attitude, the quantity an IMU measures; same convention as
hidden_estimator.py: v_dot = a_i - a_j with -a_j = -g e3 + R_j f_Tj e3 / m_j):

    v_bar_dot = a_hat - a_j + k1 (v_m - v_bar)
    a_hat_dot = k2 (v_m - v_bar),          k1 = 2 omega_v, k2 = omega_v^2      (N4.1)

Error dynamics (v_tilde = v - v_bar, a_tilde = a_i - a_hat; [Derived], note 4 §2):
    v_tilde_dot = a_tilde - k1 v_tilde,  a_tilde_dot = a_i_dot - k2 v_tilde
so a_tilde / a_i_dot = (s + 2 omega_v)/(s + omega_v)^2: worst-case gain 2/omega_v (a jerk bound J gives
|a_tilde| <= 2 J / omega_v per axis after the transient); a constant a_i is tracked exactly; a jump of size D in a_i
gives a_tilde(t) = D e^(-omega_v t)(1 + omega_v t) (between 0 and D, decaying).

State (6,): [v_bar (3) m/s, a_hat (3) m/s^2], virtual frame (as the observer). Plant-agnostic (working rule 10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vsfc.dynamics import E3

GAIN_JERK_TO_A = 2.0     # times 1/omega_v: integral of the impulse response e^(-wt)(1 + wt) of (s + 2w)/(s + w)^2


@dataclass(frozen=True)
class AccelerationFilter:
    """x_star m; m_j kg; g m/s^2; omega_v 1/s (filter speed)."""

    x_star: float
    m_j: float
    g: float
    omega_v: float

    @property
    def gains(self) -> tuple[float, float]:
        return 2.0 * self.omega_v, self.omega_v ** 2

    def derivatives(self, q: np.ndarray, e_dot_meas: np.ndarray, thrust_vec: np.ndarray) -> np.ndarray:
        """Time derivative of q = [v_bar, a_hat] (6,).

        e_dot_meas: camera feature rate (3,) 1/s, so v_m = x* e_dot; thrust_vec: physical R_j f_Tj e3, (3,) N."""
        v_bar, a_hat = q[0:3], q[3:6]
        innov = self.x_star * np.asarray(e_dot_meas, float) - v_bar
        k1, k2 = self.gains
        minus_a_j = -self.g * E3 + np.asarray(thrust_vec, float) / self.m_j
        return np.concatenate([a_hat + minus_a_j + k1 * innov, k2 * innov])

    def restart(self, q: np.ndarray, e_dot_meas: np.ndarray) -> np.ndarray:
        """Handover hidden -> visible (note 4 §5): v_bar <- v_m, a_hat kept."""
        q = np.asarray(q, float).copy()
        q[0:3] = self.x_star * np.asarray(e_dot_meas, float)
        return q

    def jerk_bound_error(self, J: float) -> float:
        """Per-axis worst-case |a_tilde| after the transient for |da_i/dt| <= J (m/s^2)."""
        return GAIN_JERK_TO_A * J / self.omega_v
