# I. Introduction

<!-- Draft 1, 2026-11-24. Source: docs/gap_statement.md. Contributions are placeholders until proved (Phase 2)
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
Ultra-wideband (UWB) ranging can measure the distance to a vehicle that the camera does not see, but existing
vision–inertial–UWB estimators exchange data between the vehicles [Xu2020]. To our knowledge, no existing method
keeps a communication-free, vision-based quadrotor formation provably stable when the leader is repeatedly hidden.

This paper extends the formation scheme of [Yi2026] to intermittent visibility of the leader. While the leader is
visible, the follower uses the observer of [Yi2026]; while it is hidden, the follower predicts the relative
motion from a model of the leader's motion and its own inertial measurements, and corrects the prediction with
the UWB range to the leader. Because a range carries no information about direction, the follower, when its
uncertainty about the leader's sideways position grows too large, adds a small probing motion to its formation
command, within its thrust limit, so that the changes in range reveal that position. No state information is
exchanged between the vehicles. The contributions are:

<!-- D43: A + C. Each item stays a placeholder until proved (Phase 2) or shown (Phase 3); drop C items if H4 fails. -->
1. **[TODO: Estimator: switched observer–predictor with UWB range correction for intermittent visual
   measurements (Section IV).]** (A)
2. **[TODO: Probing law: sideways excitation triggered by the sideways uncertainty, sharing the input bound with
   formation keeping (Section V).]** (C)
3. **[TODO: Theorem: explicit dwell-time conditions on the visible and hidden intervals under which the
   closed-loop formation error with the input-constrained controller is ultimately bounded; longer admissible
   hidden intervals with probing, at a bounded formation cost (Section VI). Keep only what is proved.]** (A + C)
4. **[TODO: Analysis of what the UWB range bounds during hidden intervals, with and without probing (check C4).]**
5. **[TODO: Simulation with a manoeuvring leader: gap-length sweeps against the method of [Yi2026], a frozen
   estimate, a camera-only Kalman predictor and A without probing, over many random seeds (Section VII). Numbers
   only from our results.]**

The rest of the paper is organized as follows. Section II reviews related work. Section III states the model and
the problem. Section IV presents the estimator and Section V the controller. Section VI analyzes stability,
Section VII reports simulation results, and Section VIII concludes.
