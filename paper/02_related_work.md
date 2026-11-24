# II. Related Work

<!-- Draft 1, 2026-11-24. Sources: reading notes in docs/literature_review.md Sec. 6. Only Verified + Read papers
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
validated experimentally. **[PENDING READ: D1, D2 — keeping the leader inside the field of view (e.g., control
barrier functions), an alternative that avoids rather than survives the loss]**

## D. Vision, Inertial and UWB Fusion and the Role of Communication

<!-- C1 (read); C2 and C3 pending -->
Ultra-wideband ranging gives a distance between two vehicles regardless of whether they see each other. Xu et al.
[Xu2020] fuse visual–inertial odometry, visual detections and UWB distances to estimate relative states in an
aerial swarm and keep the estimates when a drone is outside the camera view. Each drone, however, broadcasts its
odometry, detections and distances to the others over the UWB link; the estimator is therefore decentralized but
relies on communication, and no error bound is given. **[PENDING READ: C2 — Guo et al., UWB and odometry-based
cooperative relative localization for formation control]** **[TODO: papers that use UWB for ranging only,
without exchanging state data (check C3), and the argument that ranging is not communication.]**

## E. Summary

Each ingredient of the problem considered here has been studied: dwell-time guarantees for estimation with
intermittent visual measurements [Parikh2014, Parikh2018], closed-loop tracking under intermittent visibility for
a single pursuer [Li2026], prediction through detection dropouts in vision-based formations without guarantees
[Angadi2026, Wang2026], and vision–inertial–UWB fusion that relies on exchanged data [Xu2020]. To our knowledge,
no existing work combines a communication-free, vision-based quadrotor formation with prediction and UWB ranging
while the leader is hidden and a proof that the formation error remains bounded across hidden intervals.
**[TODO: confirm after the remaining overlap check (B7, B8, papers citing B2 and B4).]**
