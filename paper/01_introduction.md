# I. Introduction

<!-- Draft 2, 2026-11-25 (D44-D46: range + direction; probing dropped). Source: docs/gap_statement.md v3. Contributions are placeholders until proved (Phase 2)
and simulated (Phase 3). -->

Teams of quadrotors that fly in formation can cover larger areas and carry out tasks that a single vehicle
cannot. **[CITE: applications of multi-quadrotor formations]** In many environments, however, satellite
positioning is unreliable and radio links between vehicles may be limited or unwanted.
**[CITE: GNSS-denied and communication-free formation flight]** Vision-based leader–follower formation addresses
both issues: each follower measures its leader with an onboard camera and computes its own control input, so no
positioning infrastructure and no data exchange between vehicles are needed.

Yi et al. [Yi2026] recently proposed such a scheme for quadrotors. Image moments of a spherical marker on the
leader give a feature whose dynamics are linear in a virtual camera frame; an adaptive observer estimates the
relative velocity; and input-constrained controllers for the thrust vector and the attitude are learned by
off-policy reinforcement learning without the drift model. Its stability analysis assumes that the follower sees
the leader at all times. In flight this assumption is often violated: the leader can be occluded by obstacles or
other vehicles, can leave the camera's field of view during aggressive maneuvers, and can be missed by the
detector. While the leader is not visible, the observer and the controller of [Yi2026] have no measurement to act
on.

Visual measurements that come and go have been studied mainly for estimation. Switched-systems analyses bound the
estimation error when the visible periods are long enough and the hidden periods short enough
[Parikh2014, Parikh2018], and a related analysis bounds the tracking error of a single pursuer that flies a
recovery maneuver when it loses its target [Li2026]. In vision-based formations, losses of the leader have been
bridged with a Kalman filter, without a guarantee on how long the leader may remain hidden [Angadi2026].
Closed-loop control of a single quadrotor whose target measurements are intermittent has also been analysed with
switched systems [Chen2019, Liang2023a, Liang2023b, Cui2024]; there the estimate is propagated by prediction
alone, so the admissible hidden time is limited by how fast the prediction error grows.
Ultra-wideband (UWB) radios can measure the distance to a vehicle that the camera does not see, but existing
vision–UWB estimators and formation schemes exchange data between the vehicles [Xu2020, Zhang2022, Guler2023].
A distance alone, moreover, says almost nothing about the direction to the leader: while the follower flies
parallel to its leader, a sideways displacement of the leader changes the distance only to second order
[vanderHelm2019]. UWB antenna arrays can also measure the direction of arrival without exchanging state data
[Guler2018, Mathew2024], but they have not been combined with a camera in a formation, and their direction
estimates are coarse and biased. To our knowledge, no existing method keeps a communication-free, vision-based
quadrotor formation provably stable when the leader is hidden for arbitrarily long periods.

This paper extends the formation scheme of [Yi2026] to intermittent visibility of the leader. While the leader is
visible, the follower uses the observer of [Yi2026] and, at the same time, uses the camera's line of sight to
estimate the bias of its UWB direction measurement. While the leader is hidden, the follower predicts the relative
motion from a model of the leader's motion and its own inertial measurements, and corrects the prediction with
the UWB range and the bias-corrected UWB direction. The prediction is accurate at the start of a hidden interval
and degrades with time, whereas the direction measurement has an error that does not grow with time; the
estimator weights the two accordingly. No state information is exchanged between the vehicles. The contributions
are:

<!-- D44 + D45 (confirmed 2026-11-25). Each item stays a placeholder until proved (Phase 2) or shown (Phase 3). -->
1. **[TODO: Estimator: switched observer–predictor that, while the leader is hidden, fuses the prediction with
   UWB range and direction, relying on the prediction early in a hidden interval and on the direction later
   (Section IV).]**
2. **[TODO: Online calibration of the UWB direction bias from the camera while the leader is visible
   (Section IV).]**
3. **[TODO: Theorem: with the input-constrained controller, the estimation and formation errors are ultimately
   bounded for hidden intervals of any length, with a bound of the order of min(prediction drift, distance ×
   direction error), under a minimum length of the visible intervals only (Section VI). Keep only what is
   proved.]**
4. **[TODO: Analysis of what the UWB range alone can and cannot bound during hidden intervals, and why
   manoeuvring to make the range informative does not help under the thrust limit (Section VI, remark).]**
5. **[TODO: Simulation with a manoeuvring leader: sweeps of gap length, direction noise and bias against the
   method of [Yi2026], a frozen estimate, a camera-only predictor, prediction with range only and our estimator
   without bias calibration, over many random seeds (Section VII). Numbers only from our results.]**

The rest of the paper is organized as follows. Section II reviews related work. Section III states the model and
the problem. Section IV presents the estimator and Section V the controller. Section VI analyzes stability,
Section VII reports simulation results, and Section VIII concludes.
