"""Switched estimator: base observer while visible, two-stage estimator while hidden (D45, D48); note 2 §5.1.

[Ours] Modes and handovers (note 2 §5.1):
    visible            base observer, paper eq. (6) [Paper]; each UWB sample also updates the bias calibrator
                       (N2.8) with the camera direction s = e + s*
    visible -> hidden  e_hat <- last camera value e; v_hat kept; zeta_hat frozen; gap clock tau = 0
    hidden             two-stage estimator (N2.2)/(N2.4) with z = d b_c (N2.1), b_c corrected by the bias estimate
    hidden -> visible  e_hat <- camera value e; v_hat kept; zeta_hat runs again
    controller input   delta = [e, v_hat] while visible (as in the paper), [e_hat, v_hat] while hidden

Variants for ablations and baselines ([Eng], Phase 3), selected by `hidden_mode` and `calibrate`:
    hidden_mode = "two_stage" (ours), "predict" (stage 1 only: camera-only prediction, A7/B6 style),
                  "frozen" (estimate held, B1c style); calibrate = False drops the bias calibration.

Option C1 (D63, maths note 4), selected by passing `accel_filter` with an `AccelHiddenEstimator`:
    visible            also the leader-acceleration filter (N4.1) on the camera velocity (not fed to the controller)
    visible -> hidden  a_hat from (N4.1) is the hidden estimator's starting acceleration
    hidden             (N4.2) / (N4.3); v_bar held
    hidden -> visible  (N4.1) restarts: v_bar <- x* e_dot, a_hat kept
Without `accel_filter` every path is the note 2 estimator, unchanged.

Noisy camera with the note 8 camera velocity filter (D86): at a loss of sight the simulator calls `camera_handover`,
so the hidden estimator starts from the filter's velocity (and, with C1, acceleration); exact camera: never called.

Plant-agnostic (working rule 10): the caller decides visibility, passes measurements, integrates `derivatives`
inside its RK4 step, and calls `begin_step` / `uwb_sample` between steps (discrete events). State layout as the
base observer: z = [e_hat (3), v_hat (3), zeta_hat (1)]; with C1, z (13) = [.., a_hat (3), v_bar (3)]
(`n_states`).
"""

from __future__ import annotations

import numpy as np

from vsfc.acceleration_filter import AccelerationFilter
from vsfc.bias_calibration import DirectionBiasCalibrator
from vsfc.hidden_estimator import AccelHiddenEstimator, TwoStageHiddenEstimator
from vsfc.observer import AdaptiveVelocityObserver
from vsfc.uwb import corrected_position

HIDDEN_MODES = ("two_stage", "predict", "frozen")


class SwitchedEstimator:
    def __init__(self, observer: AdaptiveVelocityObserver, hidden: TwoStageHiddenEstimator | AccelHiddenEstimator,
                 s_star: np.ndarray, hidden_mode: str = "two_stage", calibrate: bool = True,
                 calibrator: DirectionBiasCalibrator | None = None, accel_filter: AccelerationFilter | None = None):
        if hidden_mode not in HIDDEN_MODES:
            raise ValueError(f"hidden_mode must be one of {HIDDEN_MODES}")
        if (accel_filter is None) == isinstance(hidden, AccelHiddenEstimator):
            raise ValueError("C1: AccelHiddenEstimator and accel_filter go together")
        self.accel_filter = accel_filter
        self.n_states = 7 if accel_filter is None else 13
        self.observer, self.hidden, self.s_star = observer, hidden, np.asarray(s_star, float)
        self.hidden_mode, self.calibrate = hidden_mode, calibrate
        self.calibrator = calibrator or DirectionBiasCalibrator()
        self.visible = True
        self.t_lost = 0.0
        self.z_meas: np.ndarray | None = None      # latest bias-corrected UWB position (N2.1), held
        self.e_last = None                         # last camera feature error seen

    # ---- discrete events (between integration steps) ----
    def begin_step(self, t: float, visible: bool, z: np.ndarray, e_meas: np.ndarray | None,
                   e_dot_meas: np.ndarray | None = None) -> np.ndarray:
        """Apply mode changes at time t. e_meas (and, for C1, e_dot_meas): camera values if visible, else ignored.
        Returns the (possibly reset) estimator state."""
        z = np.asarray(z, float).copy()
        if visible:
            e_meas = np.asarray(e_meas, float)
            if not self.visible:                   # hidden -> visible: reset e_hat to the camera value
                z[0:3] = e_meas
                if self.accel_filter is not None:  # C1: (N4.1) restarts, v_bar <- x* e_dot, a_hat kept
                    z[10:13] = self.accel_filter.restart(np.concatenate([z[10:13], z[7:10]]), e_dot_meas)[0:3]
            self.e_last = e_meas
        elif self.visible:                         # visible -> hidden
            self.t_lost = t
            if self.e_last is not None:
                z[0:3] = self.e_last               # e_hat <- last camera value
            self.z_meas = None                     # use only samples taken during this gap
        self.visible = bool(visible)
        return z

    def camera_handover(self, z: np.ndarray, v_cam: np.ndarray, a_cam: np.ndarray) -> np.ndarray:
        """Note 8 §7 [Ours], at a loss of sight with the note 8 camera velocity filter: the hidden estimator starts
        from the filter's relative velocity (m/s) instead of the observer's v_hat, and, with C1, from its leader
        acceleration (m/s^2) instead of the (N4.1) a_hat. Called by the simulator right after `begin_step`."""
        z = np.asarray(z, float).copy()
        z[3:6] = v_cam
        if self.accel_filter is not None:
            z[7:10] = a_cam
        return z

    def uwb_sample(self, d: float, b: np.ndarray, R_j: np.ndarray) -> None:
        """One UWB sample (range (8), direction (9)). While visible it updates the bias calibrator with the camera
        direction; always it refreshes the held position measurement z (N2.1)."""
        if self.visible and self.calibrate and self.e_last is not None:
            self.calibrator.update(b, self.e_last + self.s_star, R_j)
        phi_hat = self.calibrator.estimate if self.calibrate else np.zeros(3)
        self.z_meas = corrected_position(d, b, R_j, phi_hat)

    # ---- continuous part (inside the integration step) ----
    def derivatives(self, t: float, z: np.ndarray, e_meas: np.ndarray | None, e_dot_meas: np.ndarray | None,
                    thrust_vec: np.ndarray) -> np.ndarray:
        """z_dot (7,). Visible: base observer (6) with camera e and e_dot. Hidden: the selected hidden mode."""
        if self.accel_filter is not None:
            return self._derivatives_c1(t, z, e_meas, e_dot_meas, thrust_vec)
        if self.visible:
            return self.observer.derivatives(z, e_meas, e_dot_meas, thrust_vec)
        if self.hidden_mode == "frozen":
            return np.zeros(7)
        tau = t - self.t_lost
        if self.hidden_mode == "predict":
            return self.hidden.derivatives(z, tau, thrust_vec, None)        # no measurement -> always stage 1
        return self.hidden.derivatives(z, tau, thrust_vec, self.z_meas)

    def _derivatives_c1(self, t, z, e_meas, e_dot_meas, thrust_vec) -> np.ndarray:
        """z_dot (13,) for C1: visible = base observer (6) + filter (N4.1); hidden = (N4.2)/(N4.3), v_bar held."""
        out = np.zeros(13)
        if self.visible:
            out[0:7] = self.observer.derivatives(z[0:7], e_meas, e_dot_meas, thrust_vec)
            q_dot = self.accel_filter.derivatives(np.concatenate([z[10:13], z[7:10]]), e_dot_meas, thrust_vec)
            out[10:13], out[7:10] = q_dot[0:3], q_dot[3:6]
            return out
        if self.hidden_mode == "frozen":
            return out
        z_meas = None if self.hidden_mode == "predict" else self.z_meas
        out[0:10] = self.hidden.derivatives(z[0:10], t - self.t_lost, thrust_vec, z_meas)
        return out

    def delta(self, z: np.ndarray, e_meas: np.ndarray | None) -> np.ndarray:
        """Controller state: [e, v_hat] while visible (paper), [e_hat, v_hat] while hidden."""
        e = np.asarray(e_meas, float) if self.visible else z[0:3]
        return np.concatenate([e, z[3:6]])
