# II. Related Work

<!-- Draft 2, 2026-11-25 (D44-D46: B9, B11-B13, C2-C4, C7-C9 added). Sources: reading notes in docs/literature_review.md Sec. 6. Only Verified + Read papers
are cited (rule 6); others appear as [PENDING READ]. Re-check every sentence against the note when a paper is
re-read. -->

## A. Vision-Based Formation Control of Quadrotors

Vision-based leader–follower formation lets a follower keep its position relative to a leader from onboard
images, without external positioning and without communication. **[CITE: surveys or representative works on
vision-based and communication-free UAV formation (thread A)]** Yi et al. [Yi2026] build the follower's feedback
from image moments of a spherical marker on the leader, expressed in a virtual camera frame so that the image
dynamics are linear and do not depend on the unknown depth. An adaptive observer estimates the relative velocity,
and input-constrained controllers for the thrust vector and the attitude are learned by off-policy reinforcement
learning without the drift model. They compare with the reinforcement-learning containment controller of Cheng
et al. [Cheng2024]. The analysis of [Yi2026] assumes that the leader is visible at all times.

<!-- A7: draft note, user to confirm before submission -->
Angadi et al. [Angadi2026] detect the leader with a learned detector in RGB-D images and bridge missed detections
with a constant-velocity Kalman filter; the approach is evaluated in simulation with PX4 software-in-the-loop,
without a stability analysis and without a study of how long the leader may remain undetected.
**[PENDING READ: A3, A5, A6, A9, A10, D2 — further vision-based and communication-free formation works]**

## B. Estimation With Intermittent Visual Measurements

<!-- B1c (read), B2 (abstract + intro), B7 and B3 (pending) -->
A line of work by Dixon and co-authors treats the loss of a target from the field of view as switching between a
stable mode, in which the target is seen, and an unstable mode, in which it is not. Parikh et al. [Parikh2014]
estimate the position of a target relative to a moving camera; while the target is outside the field of view the
estimate is held constant, and the estimation error is shown to be ultimately bounded if every visible period
exceeds a minimum length and every invisible period stays below a maximum length. In [Parikh2018] the estimator
instead propagates the estimate with a motion model of the target learned online, and the conditions are stated
in terms of dwell times. <!-- B2 wording to be checked on the full read (average dwell time, F4) -->
**[PENDING READ: B7 — Parikh et al., T-RO 2017, predictor with a known motion model]**
These works give guarantees for estimation with a camera only; the estimate is not used to close a control loop
of a formation. **[PENDING READ: B3 — Sinopoli et al., Kalman filtering with intermittent observations, TAC 2004]**

## C. Control With Intermittent Visibility

<!-- B4, B6 (read) -->
Li et al. [Li2026] close the loop for a single pursuer drone that follows a target: when the target is lost, the
pursuer flies to a recovery pose from which every position the target could have reached is inside the camera
view, and a generalized average dwell-time theorem bounds the tracking error, assuming that every loss is
recoverable; the method is validated in hardware. It does not address formations, and the pursuer uses no
measurement of the target during the loss. In image-based visual servoing, Wang et al. [Wang2026] predict the
image moments of a static gate with a Kalman filter during short visual degradation and use a terminal-constraint
model predictive controller; stability is established for the case without feature loss, and the method is
validated experimentally.

<!-- B9, B11, B12, B13 (user pass 1, checked against the PDFs) -->
For a single quadrotor that tracks a target with intermittent measurements, switched-systems designs give
closed-loop guarantees. Chen et al. [Chen2019] switch between an observer while feedback is available and an
open-loop predictor while it is not, and derive a minimum feedback dwell time and a maximum loss dwell time for
uniform ultimate boundedness. Liang et al. model the measurement loss as a Markov process and prove mean-square
boundedness [Liang2023a], and cover both fast and slow switching with energy-dependent gains [Liang2023b]. Cui et
al. [Cui2024] estimate the target's motion with a disturbance observer and bound the tracking error under a
maximum dwell time, with air–ground experiments. In all of these the estimate is propagated by prediction alone
while the target is not measured, so the admissible loss time is finite, and none treats a formation.

**[PENDING READ: D1, D2 — keeping the leader inside the field of view (e.g., control
barrier functions), an alternative that avoids rather than survives the loss]**

## D. Vision, Inertial and UWB Fusion and the Role of Communication

<!-- C1, C2, C3a, C4, C7, C8, C9 (pass 1; C8, C9 checked against the PDFs, F16, F17). C10-C12 not yet
Verified: PENDING READ. -->
Ultra-wideband ranging gives a distance between two vehicles regardless of whether they see each other. Xu et al.
[Xu2020] fuse visual–inertial odometry, visual detections and UWB distances to estimate relative states in an
aerial swarm and keep the estimates when a drone is outside the camera view. Zhang et al. [Zhang2022] rotate a
servo-mounted camera to keep neighbours in view and fuse its detections with UWB distances and visual–inertial
odometry for consensus formation control, bridging intermittent detections by the fusion. Güler and Yıldırım
[Guler2023] combine a drone's camera, which tracks a ground leader, with UWB distances to localize ground robots
in formation, and analyse when the unmeasured states remain observable. Guo et al. [Guo2020] fuse UWB distances
with odometry for multi-UAV formation and prove that the estimation error is bounded. In all of these, the
vehicles exchange odometry, detections or distances over a radio link, and none gives a guarantee for the
periods in which the camera has lost its target.

A distance alone does not reveal the direction to the other vehicle. Van der Helm et al. [vanderHelm2019] show
that range-based relative localization between two drones becomes unobservable when they fly in parallel, which
is the nominal motion of a formation, and require relative manoeuvres. Direction can instead be measured with
several UWB antennas on one vehicle. Güler et al. [Guler2018] localize another drone with three antennas and no
explicit communication, describing the ranging exchange as similar to a laser range finder with a cooperative
receiver; ReLoki [Mathew2024] measures range and angle of arrival with a light four-antenna array, with a bearing
error of about 15° on average and larger errors at some elevations, in line of sight only.
**[PENDING READ: C12 — UWB angle of arrival on a smart sensor node (lab accuracy ~2.4°, poor generalisation to
new environments); C10, C11 — camera + UWB fusion for leader following and UAV–UGV tracking]**
None of these UWB direction works uses a camera, and none treats the loss of a visual measurement in a formation.

<!-- Argument for C3 (F16): the leader's UWB responder is cooperative hardware like the sphere marker of [Yi2026]
and carries no state information. Wording to be confirmed by the user. -->
In this paper the leader carries a UWB responder in the same role as the spherical marker of [Yi2026]: a
cooperative target that the follower measures. The radio packets carry timing information for ranging, but no
state, command or sensor data of either vehicle.

## E. Summary

Each ingredient of the problem considered here has been studied: dwell-time guarantees for estimation with
intermittent visual measurements [Parikh2014, Parikh2018], closed-loop control of a single quadrotor under
intermittent target measurements [Chen2019, Liang2023a, Liang2023b, Cui2024, Li2026], prediction through
detection dropouts without guarantees [Angadi2026, Wang2026], vision–UWB fusion that relies on exchanged data
[Xu2020, Zhang2022, Guler2023], and UWB direction finding without a camera [Guler2018, Mathew2024]. To our
knowledge, no existing work keeps a communication-free, vision-based quadrotor formation provably bounded while
the leader is hidden for periods of any length, by using UWB range and direction during those periods.
**[TODO: repeat the overlap search before submission (check C7, D46).]**
