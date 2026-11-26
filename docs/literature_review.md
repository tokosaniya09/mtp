# Literature review — working file

Started 2026-11-16 (D37). Feeds the one-page gap statement and hypothesis (D6), then Phase 2.
Rule 6 applies: a paper is cited in the thesis only when its row says **Verified** (DOI, venue, year checked on
the publisher page or dblp) AND one of us has **Read** it. Search-engine summaries are not evidence.

## 0. Our target — read this first, every session (D38)

**Goal in one sentence:** a follower quadrotor that keeps formation using its camera should keep the formation
when it temporarily cannot see the leader.

**What we want to be the first to do (all five together):**

1. **Quadrotor formation** (leader-follower, as in the base paper)
2. **No communication**: no data exchanged between vehicles (D39)
3. **Prediction during the gap**: the follower keeps estimating the leader while it is not visible
4. **Multi-modal fusion**: camera + the follower's IMU + UWB range to the leader; during the gap the UWB distance
   corrects the prediction (D40)
5. **A proof**: a bound on the estimation and formation error across gaps (how long a gap is allowed), not only
   simulation

**Approach changed (D44, 2026-11-25): A + direction sensing.** Probing (C) was not supported by the quick study
(`docs/phase2_quick_study.md`); the follower now also measures the direction to the leader with UWB (angle of
arrival or several antennas). Target claim: bounded errors for any gap length. Gates: check C7 (novelty) and
sourcing AoA accuracy incl. non-line-of-sight effects. The D43 text below is kept for the record.

**Approach chosen (D43, superseded by D44): A + C.** A = prediction + UWB range during the gap with an honest dwell-time
bound (UWB only bounds the error along the line of sight). C = **active probing**: when the sideways uncertainty
grows too large, the follower adds a small sideways motion, within the thrust limit beta, so that the range
changes reveal the sideways position while it keeps the formation. A is the guaranteed base and the fallback;
C is the novelty. New point to score papers on: **6. Moves to gain information while hidden** (see §0.2).

Rule against drifting: before we spend time on a paper, ask "does it tell us whether someone already does
1–5, or give us a tool for one of them?" If neither, skip it.

The gap holds only if, after reading, **no** paper has all five. Each paper's score is in §0.2.

### 0.1 Key findings so far (each backed by a paper we have read)

| # | Finding | Source (ID) | Read? | Date |
|---|---|---|---|---|
| F1 | Dwell-time framework: error stays bounded if every visible period is long enough and every hidden period short enough; works for ANY observer that converges exponentially while visible (Assumption 3) | B1c, Theorem 1 | Yes (user pass 1; checked against the PDF) | 2026-11-22 |
| F2 | That framework freezes the estimate during the gap (x_hat_dot = 0): the most pessimistic choice; error can blow up in finite time while hidden | B1c, Sec. IV, eq. (36) | Yes | 2026-11-22 |
| F3 | It is estimation only (no controller, no formation), single camera, no communication, no simulation in the conference version | B1c | Yes | 2026-11-22 |
| F4 | **Predicting during the gap (instead of freezing) is already done, with proof, for estimation:** Parikh et al. use a predictor with a known (T-RO 2017, per B4) or online-learned (B2, T-RO 2018) target motion model; the condition relaxes to an average dwell time. Estimation only, single camera, no formation, no closed loop | B2 abstract + intro; B4 Sec. 2 | B2 abstract only; B4 yes | 2026-11-23 |
| F5 | Closed-loop control with intermittent visibility and a stability proof exists for a single pursuer drone: switched tracker with an active recovery maneuver (back off to a pose computed from the target's reachable set); generalised average-dwell-time theorem with an additive jump; hardware experiments. No formation, no UWB, assumes recoverability | B4 Secs. 3–5, Thm 1 | Yes (user pass 1; checked against the PDF) | 2026-11-23 |
| F6 | UAV leader-follower formation with a constant-velocity Kalman filter bridging short detection dropouts exists (RGB-D + YOLO, Gazebo/PX4), but with no proof and no analysis of gap length | A7 Sec. III, IV | Draft note (user to confirm) | 2026-11-23 |
| F7 | Kalman prediction of image features through short dropouts in UAV IBVS exists (static gate, MPC), experiments only, no proof for the dropout periods | B6 Sec. 2.3, 3 | Yes (user pass 1; checked against the PDF) | 2026-11-23 |
| F8 | The best-known vision–IMU–UWB swarm estimator **does use communication**: each drone broadcasts its VIO, detections and UWB distances to all others over UWB at 100 Hz. So UWB is commonly used as a data link, which strengthens the reviewer objection in C3 | C1 Fig. 2 caption, Sec. III, V | Yes (user pass 1; checked against the PDF) | 2026-11-23 |
| F9 | A vision/IMU filter with "brief instabilities" analysis (dead-reckoning on IMU during vision loss) exists for UAV ship landing (Hespanha et al., CDC 2001, per B4). Closest multi-modal + proof precedent found so far | B4 Sec. 1–2 (citation only) | No (not yet read) | 2026-11-23 |
| F10 | The base paper's case-study leader flies at **constant velocity** (p1 = [2.5+0.4t, −1+0.5t, 0.4t]), so a constant-velocity predictor would be exact and any gap would look "solved". Our evaluation must use a **manoeuvring** leader | A0 Sec. VI; `config/paper_case_study.yaml` (A23) | Yes | 2026-11-24 |
| F12 | Closed-loop tracking control of a **single quadrotor** with intermittent target measurements and a switched-systems proof is established: deterministic dwell time (B13, TIE 2024), stochastic Markov switching with mean-square bounds (B11, TAES 2023), fast + slow switching with energy-dependent gains (B12, JGCD 2023). None is a formation, none uses UWB, none moves to gain information | B11, B12, B13 (checked against the PDFs) | User pass 1 (B12 summary pending) | 2026-11-24 |
| F13 | B9 (T-RO 2019) gives the cleanest proof template for us: observer while measured (exponential decay rate λ_s), open-loop predictor while not (growth rate λ_u plus a disturbance term d̄²/(2λ_u)), Theorem 1 = min feedback dwell time (16) + max loss dwell time (17), GUUB; plus a trajectory designed to re-enter the feedback region in time | B9 Sec. IV–VI, eqs. (16)–(22) | User pass 1, checked against the PDF | 2026-11-24 |
| F14 | **Active information gathering during measurement loss exists** (E1: expected-entropy-reduction waypoints; B4: recovery pose; B9: return trajectory), but always to regain the **same** lost measurement. None moves to make a different sensor informative while keeping formation. The observability principle behind probing is classical (bearings-/range-only target motion analysis) | E1 Sec. III-C, eq. (14); B4; B9 Sec. VI | User pass 1, checked against the PDF | 2026-11-24 |
| F15 | **Direction from UWB on a small drone is coarse.** ReLoki (4-antenna AoA, 65 g): bearing error ~15° on average in good directions, up to 45° and >100° at some elevations, range ~25 cm, fails beyond ~8 m, line of sight only, raw output "very noisy with many jumps". Three antennas on one drone (C3a): relative-position RMSE 0.70–1.42 m. At our 4 m spacing, 15° is ~1 m sideways. **So D44 gives a bound for any gap length, but a ~1 m-level one unless filtering with the IMU helps; non-line-of-sight behaviour is unstudied** (ReLoki lists it as future work) | C7 Sec. IV; C3a Table II | Pass 1, note for the user to check | 2026-11-25 |
| F16 | **C3 evidence:** most UWB formation work exchanges data over the UWB link (C1, C2, C4, C5, C6). C3a is the exception: no explicit communication, and the authors call ranging "an implicit communication mechanism, which we consider as a ranging mechanism similar to the case of the laser range finder with a receiver". Our argument can follow it: the leader carries a UWB responder that, like the base paper's sphere marker, is cooperative hardware but carries no state information | C3a Sec. III–IV; C1, C2, C4, C5, C6 | Pass 1 | 2026-11-25 |
| F17 | **Gate C7 candidates read: none uses UWB direction with a camera, none is communication-free, none has a proof for the out-of-view case.** C8 (RA-L 2022): active (servo) camera + UWB **range** + VIO, consensus formation; explicitly communicates (eq. (4) uses p_ji "obtained through communication", VIO broadcast); bridges occlusion by fusion, no proof. C9 (CEP 2023, Güler): drone camera tracks a leader UGV, UWB ranges, EKF, formation control with an observability condition on velocity; robots "exchange a limited amount of information"; 2-D, NLOS out of scope. C10 (thesis): camera (UVDAR) gives direction, UWB gives range, UKF; no proof, fusion tested in Gazebo only. C11: four UWB beacons on a UGV + camera, particle filter, tracking only (no formation). C12: UWB AoA (2 antennas, PDoA) good within ±45°, ML error models **generalise poorly to new environments** → supports calibrating the direction bias online (D45) | C8 Sec. IV-B, Fig. 3, eq. (4); C9 abstract, Secs. 1, 4; C10, C11, C12 user summaries | C8, C9 checked against the PDFs; C10–C12 user pass 1 | 2026-11-25 |
| F11 | [Derived, to be written up under C4] Range is nearly blind to sideways error: leader 4 m ahead moving 1 m sideways changes the range by only 0.12 m. Sideways motion of the follower makes range sensitive to it (1 m probe: 4.00 m vs 4.47 m for leader 1 m left vs right). Formation keeping (parallel flight) is exactly the motion that gives no direction information | Own geometry; agrees with the range-based leader-follower MAV paper's remark (C4 candidate, search summary only) | — | 2026-11-24 |

### 0.2 Score card: which papers cover which of the four points

✓ = yes, ✗ = no, ? = not read yet / unclear. Only read papers get ✓ or ✗.

Point 6 (added with D43): **moves on purpose to gain information while the leader/target is not measured**.

| ID | 1 Formation | 2 No comm. | 3 Prediction in gap | 4 Multi-modal (IMU/UWB) | 5 Proof for gaps | 6 Moves for information | Notes |
|---|---|---|---|---|---|---|---|
| A0 (base paper) | ✓ | ✓ | ✗ | ✗ (camera only) | ✗ | ✗ | Assumes continuous visual measurement |
| B1c (Parikh 2014) | ✗ | ✓ | ✗ (frozen) | ✗ (camera only) | ✓ | ✗ | Estimation only |
| B2 (Parikh 2018 T-RO) | ✗ | ✓ | ✓ (learned model) | ✗ (camera + known camera velocity) | ✓ | ✗ | Estimation only; from abstract, full read pending |
| B4 (Li 2026 HSCC) | ✗ (one pursuer, one target) | ✓ | partly (reachable set, used to plan the recovery pose) | ✗ (camera + own VIO, no UWB) | ✓ (assumes recoverability) | ✓ (flies to a pose that **regains sight**) | Active recovery, hardware |
| A7 (Angadi 2026 arXiv) | ✓ (1 leader, 1 follower) | ✓ | ✓ (constant-velocity KF) | partly (RGB-D, own IMU/GPS; no UWB) | ✗ | ✗ | Systems paper, simulation only |
| B6 (Wang 2026 arXiv) | ✗ (static gate) | ✓ | ✓ (KF on image moments) | ✗ (camera only) | ✗ (MPC stability without dropouts only) | ✗ | Experiments |
| C1 (Xu 2020 ICRA) | partly (swarm flight, estimation paper) | **✗ (broadcasts data over UWB)** | ✓ (UWB + VIO when out of FOV) | ✓ (camera + IMU + UWB) | ✗ | ✗ | Experiments |
| E1 (Pulido 2025 ACC) | ✗ (one drone, ground target) | ✓ | ✓ (particle filter + offline-trained transformer motion model) | ✗ (camera only) | ✗ | ✓ (waypoint maximising expected entropy reduction: moves where the target is likely to be **seen again**) | Gazebo + hardware, 2-D, constant altitude |
| B9 (Chen 2019 T-RO) | ✗ (single agent, path following) | ✓ (n/a) | ✓ (model-based predictor) | ✗ | ✓ (min feedback time, max loss time, GUUB) | ✓ (switching trajectory **returns to the feedback region** in time) | Feedback = the agent's OWN state in a region (e.g. GPS area), not a target. Sim + experiment |
| B11 (Liang 2023 TAES) | ✗ (one quadrotor, ground target) | ✓ | ✓ (predictor) | ✗ | ✓ (stochastic: Markov switching, mean-square bounded) | ✗ | PD position + NTSMC attitude; simulation |
| B12 (Liang 2023 JGCD) | ✗ (one quadrotor, ground target) | ✓ (GPS for own position) | ✓ (motion predictor) | ✗ | ✓ (GUUB, covers fast AND slow switching) | ✗ | Energy-dependent controller gains; simulation. User summary pending |
| B13 (Cui 2024 TIE) | ✗ (one quadrotor, ground vehicle) | ✓ | ✓ (disturbance-observer estimates of target speed/yaw rate) | ✗ | ✓ (max dwell time, Thm 1) | ✗ | Fixed-time speed controller; air-ground experiments |
| C3a (Güler 2018/2021) | partly (2 drones, relative position keeping, 2-D) | **✓ (no explicit communication)** | n/a (UWB always on; no camera) | partly (3 UWB antennas on one drone + optical flow; no camera) | ✗ | ✗ | Closest to D44 on the sensing side; RMSE 0.70–1.42 m |
| C7 (ReLoki 2024) | ✗ (localization only) | partly (each fix rides on a message transaction; no state data needed) | n/a | partly (UWB range + AoA; no camera, no IMU fusion yet) | ✗ | ✗ | Bearing ~15° average, worse at some elevations; LOS only |
| C6 (Schindler 2023 IROS) | ✓ (leader + nano-UAV swarm, nearly static) | ✗ (exchanges velocities and ranges) | n/a | partly (UWB range + odometry) | ✗ | ✗ | 38.5 cm formation error |
| C5 (Cao 2021 IROS) | ✗ (ground robots, localization) | ✗ (central server) | n/a | partly (several UWB nodes + odometry) | ✗ | ✗ | 0.31 m / 4.9° |
| C4 (van der Helm 2019) | ✓ (leader-follower flight) | ✗ (shares odometry over UWB) | n/a | partly (UWB range + shared odometry) | ✗ (observability analysis only) | partly (relative manoeuvres needed for observability) | Confirms F11 |
| C2 (Guo 2020 TCYB) | ✓ (2-D formation flights) | ✗ (UWB ranging and communication network) | n/a | partly (UWB range + odometry) | ✓ (bounded estimation error, Thms 1–2) | ✗ | Same journal as our target |
| C8 (Zhang 2022 RA-L) | ✓ (4-drone consensus formation) | **✗ (relative positions and VIO exchanged)** | ✓ (UWB range + VIO fusion while vision is lost) | ✓ (active camera + UWB range + VIO; no UWB direction) | ✗ | partly (rotates the **camera**, not the drone, to keep neighbours in view) | Closest system paper; experiments, ~5 cm RMSE |
| C9 (Güler 2023 CEP) | ✓ (air-ground leader-follower, 2-D) | ✗ (limited information exchange) | n/a (camera on the drone, not for occlusion) | partly (camera + UWB ranges) | ✗ (observability conditions only) | partly (formation controller satisfies an observability constraint) | Same group as C3a; NLOS out of scope |
| C10 (Petrík thesis) | partly (leader-follower test, Gazebo) | ? | ✓ (UKF) | partly (camera direction + UWB range) | ✗ | ✗ | Real-world fusion test not completed |
| C11 (UAV–UGV 2023) | ✗ (tracking only) | ? | ✓ (particle filter) | partly (camera + 4 UWB beacons on the UGV) | ✗ | ✗ | ~0.2 m error vs OptiTrack |

**Reading of the score card (2026-11-24):** still no paper has all six. But two points are now **weaker as
selling points on their own**:
- Point 5: closed-loop **quadrotor control with a proof under intermittent target measurements already exists**
  (B11, B12, B13, and B9 for general systems). Our proof is new only because of what it covers: a **formation**,
  the base paper's **input-constrained** controller, and **UWB + probing**.
- Point 6: moving to gain information already exists (B4, B9, E1), but always to **regain the lost measurement**
  (get the target back in view, or get back to the feedback region). Nobody so far moves to make a **different,
  non-line-of-sight sensor (range) informative while keeping the formation**. That is the remaining novelty of
  part C. The underlying principle (own-ship manoeuvres make range-only or bearing-only tracking observable) is
  classical target-motion-analysis knowledge (e.g. E1's ref. [11], Skoglar et al. 2009, bearings-only tracking),
  so we must cite it and not claim the principle itself (new check C6).

### 0.3 Candidate claims (hypotheses, NOT results)

A claim moves to "supported" only when our own proof or experiments back it.

| # | Candidate claim | Depends on | Status |
|---|---|---|---|
| H1 | Predicting the leader's motion during the gap (instead of freezing the estimate) makes the error grow more slowly, so the allowed gap in a B1c-style dwell-time theorem is longer: "our method tolerates gaps N times longer than a frozen estimate, with a proof" | Open check C1 below; Phase 2 theory and simulation | **Not new on its own (F4)**: Parikh et al. already prove this for estimation. Still usable inside the closed-loop formation (H3) and as a baseline/ablation |
| H3 | **Closed-loop version:** with the base paper's observer and constrained controller, prediction + UWB range during the gap keeps the FORMATION error (not only the estimate) bounded, with explicit conditions on visible/hidden times; the cascade stays stable | H1, H2, C1, C4; Phase 2 | Hypothesis (current main candidate) |
| H2 | Adding the UWB distance during the gap keeps the error bounded for longer gaps than prediction alone (possibly any gap length in some directions, since range corrects the distance but not the bearing) | C3, C4; Phase 2 | **Weakened (F11):** range bounds only the along-line-of-sight error; the sideways error, which dominates when the leader turns, still grows. Part A of D43 |
| H4 | **Active probing (part C of D43):** a sideways probing motion, switched on when the sideways uncertainty is high and sharing the thrust limit beta with formation keeping, makes the sideways error grow more slowly or stay bounded, so the allowed hidden period is longer than with A alone; the formation cost of probing is explicitly bounded | C4, C5; quick simulation; Phase 2 theory | **Not supported by the quick study (2026-11-25, `docs/phase2_quick_study.md`):** probing needs 2–4 s per cycle under the thrust limit and cannot keep up with a manoeuvring leader; no reduction of the estimation error. Replaced by H5 (D44) |
| H5 | **Main claim (D44, D45):** with prediction + UWB range and direction while hidden (prediction weighted early, direction later), the estimation and formation errors stay bounded for hidden periods of **any length**; ultimate bound ≈ min(prediction drift, distance × direction error); only a minimum visible time is needed | C1, C3, C7 (passed, D46); maths note 2; Phase 2 | Hypothesis; quick study consistent (4.6 m range-only vs 1.2 m at 15°, 0.44 m at 5°, for 5 s gaps) |
| H6 | Camera-based calibration of the UWB direction bias while the leader is visible shrinks the bound in H5 from distance × (bias + noise) towards distance × noise | F17 (C12: error models do not generalise); Phase 2 | Hypothesis; not yet simulated |

### 0.4 Open checks that could break the plan

| # | Check | Why it matters | Who | Status |
|---|---|---|---|---|
| C1 | Does the base paper's observer (6) satisfy B1c's Assumption 3 (exponential convergence while visible)? Its proof gives bounded (boundary-layer) convergence, not exact exponential convergence | If not, the B1c template needs an ultimately-bounded version before H1 can be proved | Maths check, then explained to the user | **Answered 2026-11-24 (`docs/phase2_maths_note.md` §6), user to read:** not exactly (exponential only to a ball; adaptive gain does not decay); use the additive-term dwell-time form of B4 |
| C2 | Do A7, B4, B6 or C1 already have all five points? | If one does, our gap is gone and we change direction | User reads, both judge | **Answered 2026-11-23: no** (score card). Re-check with every new paper |
| C3 | Is UWB ranging accepted as "no communication"? Standard two-way ranging exchanges radio packets (with timestamps, no state data); other schemes need clock sync. How do communication-free papers treat it? | Likely reviewer objection to D40; we need a cited argument | User reads thread C | **Largely answered 2026-11-25 (F16):** C3a does UWB localization of another drone without explicit communication and frames ranging as "implicit communication ... similar to a laser range finder with a receiver". Argument: the leader's UWB responder is cooperative hardware like the sphere marker, with no state data. Most other UWB work does exchange data (C1, C2, C4, C5, C6), so we must state this clearly. **Wording in paper Sec. II-D confirmed by the user 2026-11-26** |
| C4 | Range-only measurements give distance, not direction: which parts of the relative position stay unobservable during the gap? | Decides what H2 and H4 can promise | Maths check, then explained to the user | **Answered 2026-11-24 (`docs/phase2_maths_note.md` §2–§5), user to read:** range covers along the line of sight; sideways needs oscillating probing in both sideways axes (regressor rank 3 → 7 of 9) |
| C7 | **Novelty gate for D44:** is there a communication-free, vision-based UAV formation (or leader following) that uses UWB range + direction (AoA / multi-antenna) when the camera loses the leader, especially with a stability proof? Candidates to read first: C5, C6, C7 (UWB AoA / multi-antenna), C3a | If one exists with a proof, the claim narrows again | Search, then user reads | **Papers read so far (2026-11-25): none combines a camera with UWB direction, and none has a proof for gaps** (C3a, C5, C6, C7; C2/C4 range only). Web search done 2026-11-25: no paper with camera + UWB direction + no communication + proof. **Candidates C8–C12 checked 2026-11-25 (F17): gate passes for now.** The closest are C8 (camera + UWB range + VIO formation, but communicates and has no proof) and C9 (camera + UWB, communicates, observability analysis only). Our claim must be the combination: no communication + UWB **direction** during the gap + proof of a gap-length-independent bound + camera-calibrated direction bias. Re-check before submission |
| C13 | Does the base paper's closed loop (learned input-constrained controller) admit an ISS-type bound with respect to state-estimate error, under its input limit β? | Needed to carry the estimation theorem of maths note 2 to the **formation** error; a saturated double integrator is not globally ISS, so the result will be regional | Maths check (re-read the paper's controller proof) | **Answered 2026-11-26 (`docs/phase2_maths_note3.md` §3):** the paper proves nominal stability only; our level-set test on the learned critic shows regional boundedness (region ~9–10 m per axis) but a large gain (4.65–7.16 m per m/s² of leader acceleration, ~5 m per m/s of velocity error). Handling: user decision (note 3 §4) |
| C6 | Classical own-ship-manoeuvre literature for bearings-only / range-only target motion analysis (observability needs the observer to manoeuvre): find 1–2 standard references to cite for the principle behind probing | So that part C claims the closed-loop formation version, not the principle | Search, then user reads | Open |
| C5 | **Thread E, prior art on active sensing:** has anyone moved a robot/drone to localise a target from range-only (or bearing-only) measurements, especially while keeping a formation? ("active sensing", "observability-aware trajectory", "range-only target localization", "persistent excitation") | Decides whether H4 is new | Search, then user reads | **Partly answered 2026-11-24 (F14):** active information gathering exists (E1, B4, B9) but only to regain the same measurement; C stays new in its formation/range form, pending C6 |

## 1. Review question

> When a follower's visual measurement of its leader is intermittent (occlusion, leader outside the field of
> view, detector failure), how do existing methods keep the leader-state estimate and the formation stable,
> and what do they guarantee?

Sub-questions each paper is read against:

1. **Measurement loss:** is it modelled at all? As what (FOV exit, occlusion, random dropout, bounded-length gap)?
2. **During the gap:** what does the estimator/controller do (hold, open-loop prediction, other sensor, stop)?
3. **Guarantee:** is there a proof for the gap (bounded error, dwell-time condition, ultimate bound), or only
   for continuous measurement?
4. **Sensors and communication:** camera only? UWB? IMU? Is any inter-vehicle communication needed?
5. **Leader motion:** constant velocity, bounded acceleration, known model, learned model?
6. **Validation:** simulation, experiment; how long are the gaps tested?

## 2. Threads

| Thread | Topic | Why we need it | Lead |
|---|---|---|---|
| A | Vision-based (IBVS / bearing) formation and leader-follower control of UAVs; what they assume about visibility | Shows whether our gap (Limitation 8 of the base paper) is already filled | User |
| B | Estimation with intermittent measurements: predictor/observer switching, dwell-time conditions, Kalman filtering with missing observations | The theory Phase 2 will most likely build on (TCYB expects a stability result, D36) | Both |
| C | Vision–UWB–IMU fusion for relative localization; how "communication-free" work treats UWB | Decides the open UWB question (D36) | User |
| D | Keeping the leader visible: FOV constraints, control barrier functions, re-acquisition / search | Alternative to "survive the gap" is "avoid the gap"; we must position against it | User |

## 3. Search log

| Date | Who | Tool | Query | Kept |
|---|---|---|---|---|
| 2026-11-16 | User | web search | vision-based leader-follower formation control quadrotor occlusion intermittent visual measurement observer | A3, A4, A5, A6, D1 |
| 2026-11-16 | User | web search | image-based visual servoing target tracking intermittent feedback dwell-time predictor observer switched systems | B1, B2 |
| 2026-11-16 | User | web search | vision UWB IMU fusion relative localization multi-UAV leader follower formation without communication | C1, C2, A2 |
| 2026-11-16 | User | web search | field-of-view constrained visual servoing formation control quadrotors leader loss recovery communication-free | D1, D2 |
| 2026-11-22 | User | web search (extended) | intermittent measurements dwell time observer visual target tracking 2024 2025 IEEE | B4, B5 |
| 2026-11-22 | User | web search (extended) | vision-based formation control UAV visual occlusion leader lost prediction re-acquisition 2025 | A7, A8 |
| 2026-11-22 | User | web search (extended) | image-based visual servoing quadrotor intermittent visual feedback feature loss observer 2024 2025 2026 | B6 |
| 2026-11-22 | User | web search (extended) | UWB vision relative localization UAV swarm formation without communication 2024 2025 | A9, A10 |
| 2026-11-24 | User | web search (extended) | intermittent measurements target tracking switched systems dwell time vision 2023 2024 2025 Dixon motion model | B5 (again), B10 |
| 2026-11-24 | User | web search (extended) | UWB ranging only relative localization multi-UAV formation without communication range and bearing occlusion | C2 (again), C5 |
| 2026-11-24 | User | web search (extended) | leader-follower quadrotor formation intermittent visual measurement occlusion observer stability proof dwell time | A3, A7 (again); nothing with all five points |
| 2026-11-24 | User | web search (extended) | "intermittent" visual feedback UAV tracking moving target switched observer predictor average dwell time 2024 2025 2026 IEEE | B9, B10 |
| 2026-11-24 | User | web search | UWB angle of arrival AoA relative localization drone following leader without communication | C3a, C4, C6, C7 |
| 2026-11-25 | User | web search (extended) | UAV leader-follower formation camera UWB angle of arrival fusion visual occlusion relative localization without communication | C8, C9 (gate C7); nothing with camera + UWB direction + no communication |
| 2026-11-25 | User | web search (extended) | vision UWB fusion relative localization drone when target out of camera field of view bearing range estimator stability | C8, C10, C11; no stability analysis for the out-of-view case found |
| 2026-11-25 | User | web search | UWB AoA angle of arrival accuracy non-line-of-sight NLOS DW3000 phase difference of arrival degrees error drone | C12 (~2.4° in the lab); NLOS degradation only qualitative |
| 2026-11-24 | User | Google Scholar "cited by" | Papers citing B2 (Parikh 2018 T-RO) and B4 (Li 2026 HSCC) | B5 identified, B11–B17, E1–E4; rest screened out (§4 Thread E note) |

## 4. Paper table

Status columns: **Verified** = bibliographic data checked (where); **Read** = who read it and to which pass
(1 = abstract/intro/conclusion/figures, 2 = full read without proofs, 3 = proofs and equations).
Rows marked *candidate* came from a search summary only: details may be wrong until verified.

### Thread A — vision-based formation

| ID | Paper | Verified | Read | Relevance (one line, after reading) |
|---|---|---|---|---|
| A0 | Yi, Liu, Duan, Qiu, "Input-Constrained Visual Servoing Formation Control for Quadrotors Using Off-Policy Reinforcement Learning," IEEE Trans. Cybern. 56(6):3540–3550, 2026, DOI 10.1109/TCYB.2026.3656290 | Yes (PDF) | Both, pass 3 | Base paper; assumes continuous visual measurement |
| A1 | Base paper's own references on vision-based formation (list to be extracted from its Introduction) | — | — | **User task 1** |
| A2 | *candidate:* Evangeliou et al., Frontiers in Robotics and AI, 2022 (published online 2021), DOI 10.3389/frobt.2021.777535 — marker-based leader-follower UAV formation without RF communication; reports tolerance to missed frames. Title to confirm | DOI from URL only | — | |
| A3 | *candidate:* "Vision-Based Formation Control of Quadrotors Using a Bearing-Only Approach," Robotics (MDPI) 13(8):115, 2024. Authors and DOI to confirm | No | — | |
| A4 | *candidate:* RL-based IBVS formation paper with a "leader observer" for GNSS-denied quadrotors without inter-vehicle communication (likely same group as the base paper). Title, authors, venue to identify | No | — | |
| A5 | *candidate:* NTU paper, leader-follower wheeled robots, sliding-window Bayesian estimator fusing odometry with sparse vision when detection drops out. Full reference to identify | No | — | |
| A6 | *candidate:* IEEE TCST 2020, nonholonomic robots, stereo camera, particle filter for intermittently available leader observations. Full reference to identify | No | — | |
| A7 | D. Angadi, N. Budda, V. Agarwal, R. A. Mulasa, R. Killamsetty, M. Samshad, N. Kemsaram, "Vision-Based Leader-Follower Formation Control for Cooperative UAVs in GPS-Degraded Environments," arXiv 2609.01420, Sept. 2026 (preprint). PDF in `papers/` | Yes (PDF first page) | Draft note; user to read | Formation + KF bridging dropouts, no proof. See note A7 |
| A8 | *candidate (recent):* "Towards Agile Vision-Based Multi-UAV Flight: Revisiting State Estimation," arXiv 2609.39611, 2026. Content not yet checked | No | — | |
| A9 | *candidate (recent):* vision-based UAV swarm cooperation without GNSS, active ranging or explicit communication, Drones (MDPI) 10(1):65, DOI 10.3390/drones10010065 (2025/26) | DOI from URL only | — | Communication-free precedent |
| A10 | *candidate:* bio-inspired compact UAV swarms without communication and external localization (UVDAR markers), arXiv 2303.02989, 2023; published version to find | No | — | Communication-free precedent |

### Thread B — estimation with intermittent measurements

| ID | Paper | Verified | Read | Relevance |
|---|---|---|---|---|
| B1c | A. Parikh, T.-H. Cheng, R. Licitra, W. E. Dixon, "A Switched Systems Approach to Image-Based Localization of Targets that Temporarily Leave the Field of View," Proc. 53rd IEEE Conf. Decision and Control (CDC), Los Angeles, Dec. 2014, pp. 2185–2190, DOI 10.1109/CDC.2014.7039722. PDF: `papers/A_switched_systems_approach_...pdf` | Yes (PDF metadata and first page) | User pass 1 (2026-11-22); checked against the PDF | Estimation only (no control). Estimate frozen during the gap; error bound by dwell-time conditions. Framework applies to any exponentially convergent observer (Assumption 3), so possibly to the base paper's observer (6). See note B1c |
| B1 | Journal version: same authors, "... Targets That Temporarily Leave the Camera Field of View," IEEE Trans. Control Syst. Technol. 26(6):2149–2156, Nov. 2018, DOI 10.1109/TCST.2017.2753163 | dblp + repository record; not yet seen | — | Adds experiments (per its abstract); check whether its conditions differ from B1c |
| B2 | A. Parikh, R. Kamalapurkar, W. E. Dixon, "Target Tracking in the Presence of Intermittent Measurements via Motion Model Learning," IEEE Trans. Robot. 34(3):805–819, June 2018, DOI 10.1109/TRO.2018.2821169. PDF in `papers/` | Yes (PDF first page) | Abstract + intro only | Predictor with learned motion model during gaps + proof; estimation only (F4) |
| B4 | Y. Li, B. C. Yang, S. Mitra, "Visual Tracking with Intermittent Visibility: Switched Control Design and Implementation," Proc. 29th ACM Int. Conf. Hybrid Systems: Computation and Control (HSCC '26), Saint Malo, May 2026, DOI 10.1145/3801146.3805655 (arXiv 2411.08144). PDF in `papers/` | Yes (PDF) | User pass 1 (2026-11-23); checked against the PDF | Closed-loop tracking with intermittent visibility + ADT proof + hardware (F5). See note B4 |
| B7 | *candidate (cited by B4 as [25]):* A. Parikh, T.-H. Cheng, H.-Y. Chen, W. E. Dixon, "A Switched Systems Framework for Guaranteed Convergence of Image-Based Observers With Intermittent Measurements," IEEE Trans. Robot. 33(2):266–280, 2017, DOI 10.1109/TRO.2016.2627024 | No (one web search did not find it; open the DOI) | — | Predictor with KNOWN motion model; average dwell time. Likely the most direct prior work for H1 |
| B8 | *candidate (cited by B4 as [13]):* J. Hespanha, O. Yakimenko, I. Kaminer, A. Pascoal, "Linear Parametrically Varying Systems with Brief Instabilities: An Application to Integrated Vision/IMU Navigation," Proc. 40th IEEE CDC, 2001, pp. 2361–2371, DOI 10.1109/CDC.2001.980614 | No | — | Vision + IMU, dead-reckoning during vision loss, with proof (F9) |
| B5 | Z. I. Bell, R. Sun, K. Volle, P. Ganesh, S. A. Nivison, W. E. Dixon, "Target Tracking Subject to Intermittent Measurements Using Attention Deep Neural Networks," IEEE Control Systems Letters, vol. 7, pp. 379–384, 2023. PDF in `papers/` | Venue/pages from E1's reference list [3]; DOI to confirm | — | Recent follow-up of B1/B2; estimator + predictor |
| B11 | Y. Liang, Y. Zhu, J. Yang, L. Zhang, M. Liu, "Tracking Control of Quadrotor With Intermittent Target Measurements: A Stochastic Switched Systems Approach," IEEE Trans. Aerosp. Electron. Syst., vol. 59, no. 5, pp. 5302–, Oct. 2023, DOI 10.1109/TAES.2023.3253664. PDF in `papers/` | Yes (PDF first page; last page number to fill) | User pass 1 (2026-11-24), checked against the PDF | Quadrotor tracking control, Markov switching, mean-square bounded; no formation (F12) |
| B12 | Y. Liang, J. Yang, L. Zhang, S. Baldi, B. De Schutter, "Switched Control Design for Quadrotor in Target Tracking with Complex Intermittent Measurements," J. Guidance, Control, and Dynamics, vol. 46, no. 1, Jan. 2023 (Engineering Note), DOI 10.2514/1.G006599. PDF in `papers/` | Yes (PDF first page; pages to fill) | User read; **summary pending** | Fast + slow switching, energy-dependent gains, GUUB; simulation (F12) |
| B13 | L. Cui, H. Yang, J. Ma, Z. Zuo, "Disturbance Observer Based Ground Vehicle Tracking Control Under Intermittent Feedback for Quadrotor," IEEE Trans. Ind. Electron., vol. 71, no. 10, pp. 12964–, Oct. 2024, DOI 10.1109/TIE.2023.3342273. PDF in `papers/` | Yes (PDF first page; last page to fill) | User pass 1 (2026-11-24), checked against the PDF | Quadrotor follows a ground vehicle; NDO + predictor; max dwell time; experiments (F12) |
| B14 | *candidate (cites B2):* G. Rotithor, T. Taplin, A. P. Dani, ..., "Switching of Asymptotically Stable and Uniformly Ultimately Bounded Systems With Applications to Machine Vision," IEEE Trans. ..., 2024 | No | — | **Proof tool for C1** (switching between a UUB mode and a stable mode) |
| B15 | *candidate (cites B2):* C. G. Harris, Z. I. Bell, R. Sun, E. A. Doucette, ..., "Target Tracking in the Presence of Intermittent Measurements by a Network of Mobile Cameras," IEEE CDC 2020 | No | — | Controller + estimator + predictor with several agents; check communication |
| B16 | *candidate (cites B2):* M. J. McCourt, Z. I. Bell, S. A. Nivison, "Passivity-Based Target Tracking Robust to Intermittent Measurements," ACC 2022 | No | — | Alternative (passivity) analysis of estimator–predictor switching |
| B17 | *candidate (cites B2):* A. Pulido, K. Volle, Z. I. Bell, J. J. Shin, "Transformer-based Motion Model for Robust Target Tracking under Intermittent and Noisy Measurements," IEEE/RSJ IROS 2025 | No | — | Learned motion model for the gap; low priority |
| B6 | X. Wang, Y. Cao, W. L. W. Leong, Y. R. Tan, S. Huang, S. H. R. Teo, C. Xiang, "Terminal Constraint Model Predictive Control for Image-Based Visual Servoing of UAVs with Kalman Filter-Based Moment Loss Compensation," arXiv 2605.22443, May 2026 (preprint). PDF in `papers/` | Yes (PDF first page) | User pass 1 (2026-11-23); checked against the PDF | IBVS on a static gate; KF bridges feature loss; no proof for dropouts (F7) |
| B9 | H.-Y. Chen, Z. I. Bell, P. Deptula, W. E. Dixon, "A Switched Systems Approach to Path Following With Intermittent State Feedback," IEEE Trans. Robot., vol. 35, no. 3, pp. 725–, June 2019, DOI 10.1109/TRO.2019.2899269. PDF in `papers/` | Yes (PDF first page; last page to fill) | User pass 1 (2026-11-24), checked against the PDF | **Proof template** (F13): observer/predictor switching, min/max dwell times, return trajectory |
| B10 | *candidate:* "Estimation and Tracking of a Moving Target by Unmanned Aerial Vehicles," arXiv 1906.02573 (2019). Authors, venue to confirm | No | — | UAV; image-based observers with intermittent measurements, average dwell time |
| B3 | B. Sinopoli, L. Schenato, M. Franceschetti, K. Poolla, M. I. Jordan, S. S. Sastry, "Kalman Filtering With Intermittent Observations," IEEE Trans. Autom. Control 49(9):1453–1464, Sept. 2004, DOI 10.1109/TAC.2004.834121 | Yes (dblp, author-hosted PDF) | — | Classic result: critical arrival rate for bounded error covariance. Our Kalman baseline's theory |

### Thread C — vision–UWB–IMU fusion, communication

| ID | Paper | Verified | Read | Relevance |
|---|---|---|---|---|
| C1 | H. Xu, L. Wang, Y. Zhang, K. Qiu, S. Shen, "Decentralized Visual-Inertial-UWB Fusion for Relative State Estimation of Aerial Swarm," IEEE ICRA 2020, pp. 8776–8782, DOI 10.1109/ICRA40945.2020.9196944 (arXiv 2003.05138). PDF in `papers/` | Yes (PDF) | User pass 1 (2026-11-23); checked against the PDF | Yes, it exchanges data: broadcasts VIO, detections, distances over UWB (F8) |
| C2 | K. Guo, X. Li, L. Xie, "Ultra-Wideband and Odometry-Based Cooperative Relative Localization With Application to Multi-UAV Formation Control," IEEE Trans. Cybern., vol. 50, no. 6, pp. 2590–, June 2020 (DOI likely 10.1109/TCYB.2019.2905570, to confirm). PDF in `papers/` | Yes (PDF first page; DOI and last page to confirm) | Pass 1 (2026-11-25), note written for the user to check | UWB ranging **and communication** network; bounded-error theorems for the estimate; 2-D formation flights (F16) |
| C3a | S. Güler, M. Abdelkader, J. S. Shamma, "Infrastructure-free Localization of Aerial Robots with Ultrawideband Sensors," arXiv 1809.08218, 2018. Published version (per ReLoki ref. [2]): "Peer-to-Peer Relative Localization of Aerial Robots with Ultrawideband Sensors," IEEE Trans. Control Syst. Technol., vol. 29, no. 5, pp. 1981–1996, 2021. PDF (arXiv) in `papers/` | arXiv yes; journal version to confirm | Pass 1 (2026-11-25), note written for the user to check | **Three UWB antennas on one drone, no explicit communication**; 2-D formation control; RMSE 0.70–1.42 m; key C3 and D44 reference (F15, F16) |
| C4 | S. van der Helm, K. N. McGuire, M. Coppola, G. C. H. E. de Croon, "On-board Range-based Relative Localization for Micro Aerial Vehicles in Indoor Leader-Follower Flight," Autonomous Robots, 2019, DOI 10.1007/s10514-019-09843-6 (arXiv 1805.07171). PDF (arXiv) in `papers/` | arXiv yes; journal DOI from the publisher URL | Pass 1 (2026-11-25), note written for the user to check | Range + **shared** odometry over UWB; observability analysis: no parallel flight with range only (confirms F11) |
| C5 | Z. Cao, R. Liu, C. Yuen, A. Athukorala, B. K. K. Ng, M. Mathanraj, U.-X. Tan, "Relative Localization of Mobile Robots with Multiple Ultra-WideBand Ranging Measurements," IEEE/RSJ IROS 2021, pp. 5857–5863 (per ReLoki ref. [18]); arXiv 2107.08842. PDF in `papers/` | arXiv yes; pages from a citing paper | Pass 1 (2026-11-25), note written for the user to check | Several UWB nodes per ground robot; centralized server; 0.31 m / 4.9° with odometry |
| C6 | D. Schindler, V. Niculescu, T. Polonelli, D. Palossi, L. Benini, M. Magno, "A Relative Infrastructure-less Localization Algorithm for Decentralized and Autonomous Swarm Formation," IEEE/RSJ IROS 2023. PDF in `papers/` | PDF first page; pages/DOI to fill | Pass 1 (2026-11-25), note written for the user to check | **Range-based, not AoA** (search summary was wrong); exchanges velocities and ranges; 38.5 cm formation error, 25 s convergence |
| C7 | J. Prince Mathew, C. Nowzari, "ReLoki: Infrastructure-free Distributed Relative Localization using On-board UWB Antenna Arrays," arXiv 2401.16599, 2024 (2-page extended abstract). PDF in `papers/` | arXiv yes | Pass 1 (2026-11-25), note written for the user to check | **UWB range + angle of arrival**, 4-antenna array, 65 g; bearing error ~15° average in good directions (up to 45° and >100° at some elevations); range ~25 cm up to 7 m; line of sight only (F15) |

Papers from the gate-C7 search (2026-11-25). PDFs in `papers/`; summaries in F17:

| ID | Paper | Verified | Read | Relevance |
|---|---|---|---|---|
| C8 | P. Zhang, G. Chen, Y. Li, W. Dong, "Agile Formation Control of Drone Flocking Enhanced With Active Vision-Based Relative Localization," IEEE Robot. Autom. Lett., 7(3):6359–, July 2022, DOI 10.1109/LRA.2022.3171096 (arXiv 2108.05505) | Yes (PDF title page) | User pass 1; communication and method checked against the PDF (Sec. IV-B, eq. (4)) | Closest system paper; communicates; no proof (F17) |
| C9 | S. Güler, İ. E. Yıldırım, "A distributed relative localization approach for air-ground robot formations with onboard sensing," Control Eng. Practice 135 (2023) 105492, DOI 10.1016/j.conengprac.2023.105492 | Yes (PDF title page) | User pass 1; pages 1–5 checked | Camera + UWB, limited information exchange, observability analysis only (F17) |
| C10 | V. Petrík, "Fusion of UWB-Based Distance Sensors with a Visual Relative Localization System," thesis (CTU Prague MRS group; vitpetrik.github.io/UWB-thesis). Year, degree to confirm from the PDF | Partly | User pass 1 | Camera direction + UWB range, UKF; no proof (F17) |
| C11 | "GPS-Denied UAV-UGV Relative Positioning System via Vision-UWB Fusion," IEEE (document 10241577), 2023. Authors, venue to confirm from the PDF | Partly | User pass 1 | Tracking only, 4 UWB beacons + camera, particle filter (F17) |
| C12 | "Angle of Arrival and Centimeter Distance Estimation on a Smart UWB Sensor Node" (arXiv 2312.13672), Qorvo DW3220, 2 antennas. Venue (IEEE TIM 2023 per search) and authors to confirm from the PDF | Partly | User pass 1 | **AoA accuracy source:** ~2.4° in the lab, best within ±45°; ML error models generalise poorly to new environments (F17) |

### Thread D — keeping the leader visible, re-acquisition

| ID | Paper | Verified | Read | Relevance |
|---|---|---|---|---|
| D1 | I. R. Santjoko, R. R. Suganda, M. Pan, B. Hu, "Distributed 3D Leader–Follower Formation Control with Field-of-View Safety via Control Barrier Functions," arXiv 2605.17533, May 2026 (preprint, not peer-reviewed as far as we know) | arXiv listing | — | Avoids FOV loss by a CBF filter; does not handle occlusion by obstacles (to check) |
| D2 | *candidate:* D. Dias, P. U. Lima, A. Martinoli, limited-FOV quadrotor formation control without communication, AAMAS 2016. Title, pages to confirm | No | — | |

### Thread E — active sensing: moving to gain information (check C5, D43 part C)

| ID | Paper | Verified | Read | Relevance |
|---|---|---|---|---|
| E1 | A. Pulido, K. Volle, K. Waters, Z. I. Bell, P. Ganesh, J. Shin, "Uncertainty-Aware Guidance for Target Tracking subject to Intermittent Measurements using Motion Model Learning," in Proc. American Control Conf. (ACC), Denver, CO, USA, July 2025, pp. 3140–3145. PDF in `papers/` | Yes (PDF; DOI to fill) | User pass 1 (2026-11-24), checked against the PDF | Moves to regain sight via expected entropy reduction; no proof, no formation, camera only (F14) |
| E2 | *candidate (cites B2):* L. Fairfax, P. Vela, "A Concurrent Learning Approach to Monocular Vision Range Regulation of Leader/Follower Systems," Autonomous Robots, 2024 | No | — | Leader–follower; recovering range from monocular vision with excitation (concurrent learning) |
| E3 | *candidate (cites B2):* J. Chen, "Active Information Gathering Using Distributed Mobile Sensing Networks," PhD thesis, 2021 | No | — | Background for thread E; low priority |
| E4 | *candidate (cites B2):* J. Á. Chacón Rivas, B. Yi, "A Globally Convergent Observer for Estimating Sphere Structures with Inertial Measurements," IFAC-PapersOnLine, 2025 | No | — | Sphere marker + IMU observer: related to our feature model; low–medium |

Screened out from the Google Scholar "cited by" lists of B2 and B4 (2026-11-24), not relevant to points 1–6:
AUV RL localization; motion planning around avoidance regions; multiple barrier functions; discrete concurrent
learning; packet-dropout Bayesian estimation; DMP + IBVS stitching; split covariance intersection; constrained
IBVS with barrier functions (thread D, keep in mind); YOLOv3 Tello tracking; B-spline target tracking; manipulator
fading Kalman filter; delay observers; radar/DVL papers; depth observers; trifocal tensor; airship swarms; theses
of Bell 2019, Harris 2020, Chen 2018 (Dixon group; consult only if a journal paper refers to them). B4 is cited
only by A. Datta, "Occlusion-aware tracking for drones using neural methods," MS thesis, UIUC, 2025 (gate
tracking, neural): low priority.

## 5. Reading note template (one per paper, appended to section 6)

```
### <ID> <first author year, short title>
Read by / date / pass:
1. Problem in one sentence:
2. Sensors; communication needed? (yes/no, what is exchanged):
3. Leader/target motion assumption:
4. Is measurement loss modelled? How?
5. What happens during the gap (estimator, controller)?
6. Main theoretical result and its conditions (theorem number, in words):
7. Validation (sim/experiment), longest gap tested:
8. What it does NOT do that we need:
9. One thing we could reuse (idea, proof technique, baseline, metric):
10. Things I did not understand (list them; these are questions for the next session):
```

## 6. Reading notes

### B1c Parikh 2014 (CDC), switched-systems localization of targets that leave the FOV
Read by: user, 2026-11-22, pass 1. Checked against the PDF the same day (points 1–9 below).

User's summary (own words): the paper is about following an object from its camera images; when the object is
occluded the follower estimates its position and keeps following, trying to keep the estimation error small; it
also gives how long the object must be seen to follow it correctly again.

Corrections after checking the PDF:
- It is **estimation only**: it estimates the target's 3-D position relative to a moving camera (structure from
  motion). The camera's motion is given; there is no controller and no following.
- During the gap the estimate is **not predicted**: x_hat_dot = 0 (frozen), Sec. IV. The error then grows and,
  in the worst case, can escape to infinity in finite time (the tan(.) in eq. (36)).
- It does not minimise the error; it proves the error ends up inside a ball (ultimately bounded).
- The dwell-time part is right, and there are two conditions: a **minimum** visible time and a **maximum**
  invisible time (plus a bound on the initial error).

1. Problem: give conditions under which a vision-based position estimator stays accurate when the target
   repeatedly leaves the camera's field of view.
2. Sensors / communication: one monocular camera; camera velocities known (needed in the observer); no
   communication.
3. Target motion: arbitrary, only bounded linear velocity with known bounds (Assumption 2); the target never
   goes behind the camera, even while unseen (Assumption 1).
4. Measurement loss: modelled as a switching signal between "visible" (s) and "not visible" (u); loss can happen
   at any time (deterministic, not random); only the dwell times matter.
5. During the gap: estimate held constant; no prediction, no other sensor.
6. Main result, Theorem 1 (in words): if every invisible period is shorter than pi/(2 eta), every visible period is
   longer than a minimum set by the observer's decay rate lambda_s and the Lyapunov ratio mu = c2/c1 (eqs. (23),
   (24)), and the initial error is small enough (eq. (25)), then the estimation error converges to a ball. Proof:
   W decays as exp(-lambda_s t) while visible, grows no faster than tan(eta t + ...) while not, and the
   per-cycle map (38)–(39) is shown to converge (fixed-point argument on a scalar sequence).
   Remark 4: faster observer (larger lambda_s) shortens the required visible time; the ball cannot shrink below
   the growth over one gap.
7. Validation: none in this conference version (no simulation, no experiment).
8. What it does not do that we need: no control (formation not closed through the estimate); no prediction during
   the gap (frozen estimate is very conservative); no velocity estimation of an accelerating leader; no other
   sensors (UWB/IMU); only sufficient conditions, which the authors call conservative.
9. Reusable: the proof template (decay rate while visible + worst-case growth while unseen → dwell-time
   conditions → ultimate bound) fits our problem directly, because the base paper's observer (6) has a Lyapunov
   proof while the leader is visible. A predictor in the gap should give a growth rate much slower than tan(.),
   hence longer allowed gaps: a candidate claim for Phase 2.
10. Not understood (user to fill in):

### B4 Li 2026 (HSCC), switched visual tracker with intermittent visibility
Read by: user, 2026-11-23, pass 1. Checked against the PDF.

User's summary: a drone follows an object in two modes, following and recovery; when the object leaves the FOV
the drone goes back to the position where it was visible so the object comes into view again.

Correction: the recovery pose is not "where it was visible". The tracker computes the set of all places the
target could have reached since it was last seen (reachability analysis, Sec. 3.2), then flies to a pose
(usually backing off) from which that whole set is inside the camera view (Fig. 2). Everything else is right.

1. Problem: a pursuer drone follows a moving target with a camera and must handle losing sight of it.
2. Sensors / communication: monocular camera (ArUco marker on the target), own localization by RealSense T265
   VIO; no communication.
3. Target motion: unknown trajectory, bounded acceleration/thrust (used for the reachable set).
4. Measurement loss: target leaves the view frustum or detection fails; modelled as mode switching.
5. During the gap: active recovery maneuver to the recovery pose; no point estimate of the target is
   propagated for control, only the reachable set.
6. Main result, Theorem 1: generalised average dwell time. If the pursuer spends enough time on average in the
   tracking (stable) mode, the tracking error converges to a set whose size grows with the jump terms (mu,
   multiplicative; c, additive, the forced back-off). Assumes every loss is recoverable (Definition 1).
7. Validation: hardware (Agilicious drone following a second drone, 5.6 × 5.4 × 3 m room), up to 45 % lower
   tracking error than a stop-on-loss baseline; simulation vs VATO (recovers from 150° turns where VATO fails).
8. Does not do: formation (one pursuer), UWB or other leader measurements during the gap, constrained or learned
   control, proof of recoverability itself.
9. Reusable: the additive-jump ADT theorem (Thm 1) as a proof tool; metrics "average tracking error" and
   "fraction of time visible"; its related-work section, which maps the Parikh/Dixon line (F4, B7) and Hespanha
   2001 (B8).
10. Not understood (user to fill in):

### C1 Xu 2020 (ICRA), decentralized visual-inertial-UWB fusion for aerial swarms
Read by: user, 2026-11-23, pass 1. Checked against the PDF.

User's summary: a swarm of drones that move together; each drone uses camera, IMU and UWB to know the others'
positions, and they use no other communication.

Correction (important for C3): **they do communicate.** Fig. 2 caption: the sensor data "are processed, then
broadcast to all the other terminals ... All the communications between the devices are through UWB broadcast";
Sec. V: "broadcasting data at 100 Hz with synchronized time stamps". Each drone shares its VIO and detections, so
the UWB radio is both a ranging sensor and a data link. The paper calls itself "decentralized", which means no
central computer, NOT no communication. Watch for this word in other papers.

1. Problem: relative position and yaw between drones of a swarm, without GPS, motion capture or anchors.
2. Sensors / communication: stereo camera, IMU, UWB on every drone; communication yes (VIO, detections,
   distances broadcast over UWB, also to a ground station for monitoring and commands).
3. Motion assumption: none special; VIO of each drone.
4. Measurement loss: drones outside the camera FOV are handled by UWB distance + shared VIO.
5. During the gap: optimization over a sliding window with UWB + VIO keeps the estimate.
6. Theory: none (optimization-based estimator; no stability or error bound).
7. Validation: indoor/outdoor flights, up to 5 drones, centimetre-level error vs motion capture.
8. Does not do: no communication-free operation, no control design, no proof.
9. Reusable: the UWB noise and accuracy figures (realistic UWB model for our simulation); evidence for C3.
10. Not understood (user to fill in):

### B6 Wang 2026 (arXiv), terminal-constraint MPC for IBVS with Kalman moment-loss compensation
Read by: user, 2026-11-23, pass 1. Checked against the PDF.

User's summary: the drone follows an object using the camera; when the object is out of sight a Kalman filter
predicts the position.

Corrections: the target is a **static gate** (autonomous gate traversal), not a moving object. The Kalman filter
predicts the **image moments** (the image features), not a 3-D position.

1. Problem: IBVS of a UAV under input/state constraints, robust to short loss of image features.
2. Sensors / communication: one RealSense D435i camera; no communication.
3. Target motion: static.
4. Measurement loss: "short-term visual degradation" (blur, occlusion); not modelled formally.
5. During the gap: Kalman filter predicts the image moments; MPC keeps running on the prediction.
6. Theory: terminal-constraint MPC claimed stable and recursively feasible WITHOUT dropouts; nothing about
   dropout length.
7. Validation: real flights in a motion-capture room; RMSE tables; gap lengths not reported.
8. Does not do: moving target, formation, proof for gaps, other sensors.
9. Reusable: shows a KF-on-features baseline is the "obvious" engineering fix; we should include one as a
   baseline.
10. Not understood (user to fill in):

### A7 Angadi 2026 (arXiv), vision-based leader-follower formation in GPS-degraded environments
Draft note, 2026-11-23, pass 1 (user to read and correct).

1. Problem: a follower UAV keeps formation with a leader using an onboard RGB-D camera when GPS degrades.
2. Sensors / communication: RGB-D camera, YOLOv8 detector; own IMU/GPS when available; the leader's state is not
   communicated (the simulation includes "communication dropouts"; check what that refers to).
3. Leader motion: lines and circles at moderate speed; constant-velocity Kalman filter.
4. Measurement loss: missed detections, leader leaving the FOV; not modelled formally.
5. During the gap: the KF "interpolates the relative pose between successful detections".
6. Theory: none.
7. Validation: XTDrone (Gazebo + PX4 SITL), 1 leader + 1 follower, RMSE tables; gap lengths not reported.
8. Does not do: proof, long occlusions, UWB, constrained control.
9. Reusable: setup is close to our Phase 3 Gazebo plan; constant-velocity KF is a natural baseline.
10. Not understood:

### E1 Pulido 2025 (ACC), uncertainty-aware guidance with intermittent measurements
Read by: user, 2026-11-24, pass 1. Checked against the PDF.

User's summary: the drone follows a vehicle moving on the ground. It uses a transformer neural network to learn the
vehicle's movement when it is visible and a particle filter to predict the position when the vehicle is not in
view. Simulations with a quadcopter and a TurtleBot performed better than the baseline.

Corrections:
- The transformer motion model is trained **offline** from half an hour of earlier position data (Sec. V-B), not
  while the target is visible.
- The **main contribution was missing**: an information-driven **guidance law**. The drone picks its next waypoint
  as the one with the maximum expected entropy reduction (eqs. (8)–(14)), i.e. it **moves to where it is most
  likely to see the target again**. This is point 6 of our score card.
- Validation: Gazebo simulation (10 runs) **and** hardware (quadcopter + TurtleBot, motion capture), against
  three baselines (lawnmower, particle-filter mean, Kalman filter).

Key points: one drone at constant altitude, 2-D target on a road network, camera only, no proof, no formation.
Relevance: closest work to part C so far, but it moves to **regain the camera measurement**, not to make another
sensor informative while keeping formation (F14).

### B9 Chen 2019 (T-RO), switched path following with intermittent state feedback
Read by: user, 2026-11-24, pass 1. Checked against the PDF.

User's summary: the drone keeps moving on a desired path. It uses an observer when feedback is available and a
predictor when it is not, switches between the two, and the error stays bounded. It also states how long the
drone can stay outside the feedback-available region.

Corrections / additions:
- It is written for a **general uncertain nonlinear system** $\dot x = f(x,t)+v+d$; the experiment uses a
  quadcopter.
- "Feedback" is the agent's **own state**, available only inside a known region (e.g. where GPS or a landmark is
  available). It is not about seeing a target.
- The agent **plans its own return**: a switching trajectory re-enters the feedback region before the error grows
  too large (Sec. VI).

Main result (Theorem 1): GUUB if every visit to the feedback region lasts at least (16) and every absence at most
(17). Lyapunov function decays at $\lambda_s$ with feedback and grows at $\lambda_u$ plus a disturbance term
$\bar d^2/(2\lambda_u)$ without. Reusable: **proof template for Section VI** (F13), including the additive term
we need for C1.

### B11 Liang 2023 (TAES), quadrotor tracking with intermittent target measurements, stochastic switching
Read by: user, 2026-11-24, pass 1. Checked against the PDF.

User's summary: the drone follows a target using two modes, measurement available and unavailable. It uses a
Markov process to switch between the two modes and designs a different PD controller for each mode. When
measurements are lost the drone uses the predicted position to follow the object with the PD controller.

Check: correct. Additions: the target is on the ground; the attitude loop is a nonsingular terminal sliding-mode
controller and the position loop PD; the result is **mean-square boundedness** (stochastic), and the paper
argues that Markov switching is more realistic than deterministic dwell-time bounds, because losses are random.
Simulation only. Relevance: reviewers may ask why we use deterministic dwell times; this paper is the
alternative (F12).

### B13 Cui 2024 (TIE), disturbance-observer-based ground vehicle tracking under intermittent feedback
Read by: user, 2026-11-24, pass 1. Checked against the PDF.

User's summary: following a quadrotor between intermittent measurements; measurements used when available,
prediction when not; an energy-dependent controller adjusts gains to handle rapid and slow switching.

Corrections:
- The quadrotor follows a **ground vehicle** (not another quadrotor).
- The "energy-dependent gains for fast and slow switching" belong to **B12** (Liang 2023 JGCD), not to this paper.
- What this paper does: a nonlinear **disturbance observer** treats the target's unknown speed and yaw rate as a
  disturbance and estimates them; when the target is lost, the controller uses these estimates to predict; a
  **fixed-time velocity controller**; Theorem 1 gives a **maximum** time without measurement; **experiments** on
  an air–ground platform.

Relevance: F12. The disturbance-observer view (leader motion as an estimated disturbance) is close to the base
paper's adaptive term $\bar\zeta$.

### B12 Liang 2023 (JGCD), switched control with complex intermittent measurements
Read by: user, 2026-11-24. Summary written 2026-11-25 from the PDF at the user's request (pass 1); user to check.

Summary: a quadrotor follows a ground target whose distance it measures with on-board sensors; its own position
comes from GPS. When the target is lost, a motion predictor supplies the target's position and velocity. Earlier
switched-systems work needs every measured period to be longer than a fixed dwell time; this paper drops that
by grouping switches into "stages", so the measurement may also return only briefly (**fast switching**, e.g. the
target glimpsed through a gap between obstacles); only the time without measurement is capped ($T_i\le T_{max}$).
The position controller is PD with gains that change from stage to stage according to the system "energy"
(Lyapunov value), the **energy-dependent gains**; the attitude loop is a nonsingular terminal sliding-mode
controller. Theorem 1 gives GUUB. Simulation only.

Useful for us: (1) the remark that the error bound during a loss depends only on the loss duration and the
target's maximum velocity, so it holds for **any** predictor; (2) the "stage" idea, if our visible periods can be
very short. Still a maximum loss time, single quadrotor, no formation, no UWB.

### UWB papers read 2026-11-25 for D44 (direction) and C3 (communication)
Pass 1, written at the user's request from the PDFs; user to check. Questions asked of each: does it need
communication, how accurate is the relative position or direction, is there a proof?

**C7 ReLoki (Prince Mathew, Nowzari, arXiv 2024, 2 pages).** Four UWB modules with a tetrahedral 4-antenna array
(65 g) give range (two-way ranging) and 3-D direction (phase difference of arrival) of another agent. Communication:
each fix is part of a message transaction (handshake, one data packet, ranging, bearing); the data packet can
carry anything, so state data are not needed, but packets are exchanged. Accuracy: bearing within ~15° on average
in good directions, up to 45° near some azimuths and >100° at low elevations (electronics in the signal path);
range ~25 cm up to 7 m, unreliable from 8 m; about 20 fixes per second for two agents; raw output "very noisy with
many jumps". Only line of sight; NLOS listed as future work. No proof, no control. → F15.

**C3a Güler, Abdelkader, Shamma (arXiv 2018; IEEE TCST 2021).** An "anchor" drone carries three UWB sensors (a
right triangle, 0.44 m sides in simulation) and localizes a "tag" drone with one UWB sensor using a dual
Monte-Carlo (particle) filter, in 2-D with constant altitude and heading. **No explicit communication**; ranging is
described as "implicit communication ... similar to a laser range finder with a receiver". Simple formation
control (relative position keeping) on two drones, indoor and outdoor. Accuracy: indoor RMSE 0.70–1.42 m. No proof.
→ F15, F16; the closest sensing set-up to D44, but without a camera, without intermittency and without a proof.

**C6 Schindler et al. (IROS 2023).** Range-only (no angle of arrival) relative pose of nano-UAVs without heading
measurements, approximate maximum likelihood, no initialization needed. Communication: yes, drones receive each
other's velocities and distances (in the experiments a computer in the loop). Leader + swarm in a nearly static
formation: 38.5 cm mean formation error, 25 s convergence. No proof.

**C5 Cao et al. (IROS 2021).** Several UWB nodes on each ground robot; pose from all node-to-node ranges plus
odometry (sliding-window optimization + particle filter). Centralized: all robots send measurements to a server.
0.31 m / 4.9° with odometry (0.53 m / 7.4° without), 2-D. No proof. Notes that small node spacing needs very
accurate ranging.

**C4 van der Helm et al. (Autonomous Robots 2019).** Range-based leader-follower flight of micro air vehicles
indoors; the drones **share** velocities, accelerations, yaw rates and height over UWB. Formal observability
analysis: without a common heading, observability needs relative manoeuvres, and leader-follower flight "does not
allow for the MAVs to fly parallel trajectories" — the same conclusion as our F11. No stability proof.

**C2 Guo, Li, Xie (IEEE TCYB 2020).** UWB "ranging and communication" network: drones exchange velocities and
data packets; consensus-based fusion of direct and indirect relative-position estimates in 2-D; Theorems 1–2 prove
bounded estimation error under bounded noise; formation flights. Same journal as our target; uses communication.

## 7. Emerging gap statement (rewritten as evidence comes in)

Draft 2 (2026-11-23), after reading B1c, B4, B6, C1 and A7 (pass 1):

Prediction during visual gaps has been analysed with switched-systems proofs for **estimation** (Parikh et al.,
B1c, B2, B7) and for a **single pursuer** with an active recovery maneuver (B4). Vision-based UAV leader-follower
**formations** bridge detection dropouts with a Kalman filter but give **no guarantee** (A7), and UAV visual
servoing does the same for static targets (B6). Vision–IMU–UWB fusion keeps relative estimates outside the
camera view but **relies on broadcasting data** between vehicles and gives no bound (C1). To our knowledge
(review not finished), no work gives a communication-free, vision-based quadrotor formation controller whose
formation error is provably bounded across visual gaps, using prediction and UWB range while the leader is unseen.

Still to rule out: B7, B8, forward citations of B2/B4, communication-free UWB work (C3).
