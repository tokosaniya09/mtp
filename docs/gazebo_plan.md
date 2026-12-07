# Gazebo + PX4 SITL plan (Phase 3, step 4; D51, D87)

Status: 2026-12-06, decisions G-1..G-4 answered by the user (D88): PX4's attitude loop, synthetic camera, scenarios
A2 + A5 + B1T, 10 seeds; G-5 as recommended. Labels: [Paper], [Eng], [Ours] as elsewhere.
G0 progress (2026-12-07): WSL distribution Ubuntu-22.04 installed (`wsl --install -d Ubuntu-22.04`, 22.04.5,
systemd on, default user set up with sudo). Versions checked against the docs 2026-12-07: PX4 stable v1.18, its
`ubuntu.sh` installs Gazebo Harmonic on 22.04 (and only installs, does not build); Micro XRCE-DDS Agent v2.4.2 for
Humble; ROS 2 apt source via the `ros2-apt-source` package (1.3.0, jammy). [Eng] Harmonic is not ROS Humble's
default Gazebo (Fortress), so the `ros-humble-ros-gz*` packages are NOT installed (they would pull Fortress); our
nodes talk to PX4 through uXRCE-DDS only, ground truth from PX4 topics or gz-transport, decided at G2.
**G0 done 2026-12-07 14:08 (D90):** `scripts/gazebo/g0_install.sh` installed ROS 2 Humble, PX4 v1.18.0 (SITL built),
Gazebo 8.15 Harmonic and the XRCE agent v2.4.2 (shallow PX4 clone after E44); take-off check passed (x500 to 2.56 m
and back, `scripts/gazebo/g0_takeoff_test.sh`; `NAV_DLL_ACT = 0`, E45). GUI: `scripts/gazebo/start_gz_x500.sh`.
.wslconfig not changed (one vehicle ran fine in 3.8 GB; raise it before three vehicles, with the user's yes).
**G1 done 2026-12-07 (D91):** `ros2/vsfc_ros` package (`g1_offboard` node, `px4_io` helpers), px4_msgs v1.18.0;
offboard hover + steps with PX4's position loop and with attitude + thrust from our side (D30 + x500 rotor thrust
model, confirmed: hover u 0.728 vs 0.729 predicted, offsets <= 1 cm without integral). Stack: `scripts/gazebo/sitl_stack.sh`.
Open: periodic ~0.9 s simulation freeze every ~33 s (G-OQ1; dt rule for G2). Next: G2 (three vehicles).
WSL memory raised for G2 (user's yes, 2026-12-07): `%UserProfile%\.wslconfig` memory=6GB, swap=4GB, processors=8
(was 3.8 GB, no file); applied with `wsl --shutdown`, SITL stack checked after the restart.
**G2 started 2026-12-07 (D92):** first three-vehicle flight (seed 100) complete; observer reproduces the Python run,
formation error larger by a drag-induced lag (0.3-0.5 m) that eq. (1) does not model. User (D93): keep drag; a
drag-off flight confirmed it (lag 0.31/0.47 -> 0.07/0.08 m, `results/gazebo/g2/drag_off/`). Seeds 101, 102 repeat
the picture (D94): observer = Python within 0.003 m/s, drag lag 0.31-0.53 m. **G2 done.**
**G3 done for seed 100 (D95):** noisy camera, UWB, A2/A5 gaps, ours_c1t and kf in the ROS node (one process per
follower, Gazebo + PX4 at half speed): extra formation error over 'always' within 0.05 m of Python, estimates as in
Python. Run: `bash scripts/gazebo/fly_g3.sh <seed> <A2|A5> <methods>`, compare `scripts/gazebo/g3_compare.py`. Next: G4.
Run: `bash scripts/gazebo/fly_g2.sh <seed> [--gui]`, compare: `scripts/gazebo/g2_compare.py --seed <seed>`.
Gazebo work goes on in its own chat session.
Versions below are the intended ones and are checked against the PX4 / ROS 2 documentation at install time (G0);
if a version pairing has changed, the change is logged as a decision before going on.

## 1. Purpose

The Python simulator (Phases 1-3) uses our own plant model (eq. (1)), an ideal inner loop and simple sensor models.
Reviewers of IEEE T-Cyb expect the method to be shown on a standard, independent flight simulator. Gazebo + PX4
software-in-the-loop (SITL) gives: a different quadrotor model (motors, drag, rotor dynamics), the PX4 flight stack
(its own attitude control and state estimator, real timing), and a 3-D world with obstacles. The question it
answers: **does the method keep its behaviour (bounded drift during gaps, smooth commands, near-KF accuracy) when the
plant, the inner loop and the timing are not ours?**

It is a validation, not a new study: a subset of the Python scenarios, fewer seeds, the same metrics.

## 2. Software stack (on the user's Windows laptop)

| Layer | Choice | Why |
|---|---|---|
| Linux | WSL2 with Ubuntu 22.04 | PX4 and ROS 2 are developed on Ubuntu; WSL2 runs it inside Windows |
| Flight stack | PX4 Autopilot (current stable release), SITL | standard open autopilot; multi-vehicle SITL supported |
| Simulator | Gazebo (the new "gz" Gazebo, version paired with the PX4 release) | PX4's supported simulator |
| Middleware | ROS 2 Humble + PX4's uXRCE-DDS bridge (`px4_msgs`) | standard way to drive PX4 from external code |
| Our code | a ROS 2 Python package `vsfc_ros` that imports `src/vsfc` unchanged | the estimator and controllers are plant-agnostic (working rule 10) |

Gazebo can run headless (no 3-D window) if WSL2 graphics are slow; the GUI is only for checking and for videos.

Laptop (checked 2026-12-06): 8 logical cores, 8 GB RAM, ~97 GB free on C:. WSL2 is already installed with an
Ubuntu 24.04 distribution that holds the user's other projects, and Docker Desktop. [Eng] The thesis gets its own
distribution, **Ubuntu-22.04** (`wsl --install -d Ubuntu-22.04`, no reboot needed since WSL2 is on), so nothing in
the existing Ubuntu changes. WSL2 currently gets 3.8 GB of RAM; Gazebo with three PX4 instances needs more: raise
it to ~6 GB in `%UserProfile%\.wslconfig` (`[wsl2]` `memory=6GB`), applied by `wsl --shutdown` (that also stops the
other WSL distributions and Docker Desktop for a moment), and close Docker Desktop during Gazebo runs. PX4, Gazebo
and ROS 2 need about 15-20 GB of disk.

## 3. What runs where

```
Gazebo world (leader + 2 followers, obstacles)
   |  vehicle physics
PX4 SITL x3 (one per vehicle)  <-- attitude + thrust setpoints (followers), trajectory setpoints (leader)
   |  uXRCE-DDS
ROS 2 nodes:
   leader_node      flies the leader's trajectory (same leader motion as the Python cases, D53)
   sensors_node     synthetic camera (note 7 noise + visibility), UWB (D44), from Gazebo ground truth
   follower_node x2 our SwitchedEstimator + C1 + note 8 camera filter + the paper's outer-loop controller [Paper]
   logger           records the same quantities as Phase2Trajectory -> the same metrics scripts
```

### Decisions to make (user)

| # | Question | Options | Recommendation |
|---|---|---|---|
| G-1 | Who flies the inner (attitude) loop? | (a) PX4's attitude controller, our outer loop sends attitude + thrust; (b) our full cascade sends thrust + torque | **(a)**: the formation controller (outer loop, the paper's RL contribution) and our estimator are what is tested; PX4's attitude loop is a realistic, independent inner loop. (b) needs PX4's vehicle constants to match ours and is fragile |
| G-2 | Camera in Gazebo | (a) synthetic: ground-truth relative position + note 7 noise model + visibility by ray cast through the world; (b) a rendered camera image + a simple marker detector | **(a)** first (D4: the detector is off-the-shelf, not our contribution; same noise model as the Python results); (b) optional later for a demo video |
| G-3 | Scenarios | A2, A5 (timed gaps), B1T (pillar field, turning) | all three; B2T if time allows |
| G-4 | Seeds per case | 30 as in Python, or fewer | **10** (Gazebo runs in about real time: 50 s flights, several minutes each with 3 vehicles) |
| G-5 | Methods | ours_c1t, kf, always (reference) | these three; no_calib / kf_cv stay Python-only |

## 4. Steps and time

| Step | What | Done when | Time |
|---|---|---|---|
| G0 | Install: WSL2 + Ubuntu 22.04, ROS 2 Humble, PX4 + Gazebo, uXRCE-DDS agent; build PX4 SITL | one PX4 quadrotor takes off in Gazebo from the PX4 console | 1-2 days (the user runs the commands; build after the 30-seed run, it is CPU-heavy) |
| G1 | One vehicle in offboard mode from ROS 2: hover, then follow a setpoint from a Python node | stable hover and step response logged | 2 days |
| G2 | Three vehicles (leader + 2 followers); leader trajectory; followers run the paper's outer loop with the **exact** sensing (always visible) | formation held; compare with the Python 'always' run (same leader) | 3-4 days |
| G3 | Sensors (synthetic camera with noise, UWB, IMU from PX4) and gaps by timetable (A2, A5); our estimator and kf | the Python behaviour reproduced qualitatively; differences explained | 3-4 days |
| G4 | Pillar world (B1T) with ray-cast visibility | runs complete | 2-3 days |
| G5 | Runs (10 seeds x 3 scenarios x 2 followers x 3 methods = 180 flights) and the comparison table | table + figures for the paper | 3-5 days |

Total about 3-4 weeks. Each step ends with a short check and a log entry, as before.

## 5. Things that will differ from Python (expected, to be reported)

- **Rates.** Python evaluates everything every 1 ms (D34). In ROS 2 the follower node runs at ~100-250 Hz and PX4
  sends state at its own rates. Before G2, a Python check at the node rate (estimator and outer loop at 250 Hz, plant
  at 1 ms) tells how much that alone changes; it is a short run, done with the user's yes.
- **Inner loop.** PX4's attitude loop replaces ours (G-1 (a)); the outer loop's commanded thrust vector is turned into
  an attitude + collective thrust setpoint (the same mapping as D30).
- **Follower acceleration (IMU).** From PX4's estimator (accelerometer-based), not from the commanded thrust: closer
  to a real vehicle; noisier.
- **Vehicle constants.** Mass, thrust limits and drag come from the PX4 Gazebo model; the controller weights are the
  paper's (Phase 1) and are not retrained unless G2 shows they do not fit (then a decision is logged first).

## 6. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| WSL2 graphics slow or unavailable | Gazebo GUI laggy | run headless; GUI only for spot checks |
| Laptop too slow for 3 vehicles in real time | runs slower than real time | fine for SITL (lockstep); fewer seeds |
| Paper's controller weights do not fit the PX4 vehicle | poor formation in G2 | rescale by the mass/thrust ratio; retrain only as a logged decision |
| Version mismatch (PX4 / Gazebo / ROS 2) | install fails | follow PX4's documented pairing for the chosen release; log what was used |

## 7. Order with the current work

The 30-seed camera-noise comparison (D87) runs in the background until about the evening of 2026-12-07. G0 starts
with the light parts (WSL2, Ubuntu, ROS 2); the PX4 build waits until the run has finished, because it uses all CPU
cores. The user answers G-1 to G-5 before G1.
