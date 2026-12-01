# Paper outline (working plan)

Started 2026-11-24 (D41). Target venue: IEEE Transactions on Cybernetics (D36). Workflow D6: write as we go.
Every section lists what it must claim, where the content comes from, and whether it can be written now.
Labels as in the research log: [Paper] base paper, [Eng] engineering decision, [Ours] contribution.

Working title (to be chosen at the end): based on the thesis title, "Occlusion-Resilient Multi-Modal Perception
for Vision-Based Quadrotor Formation Control".

Format (D42, user decision): Markdown in `paper/`, one file per section, front matter in
`paper/00_front_matter.md`. `paper/references.md` holds only Verified entries of `docs/literature_review.md`
(rule 6); papers not yet Verified + Read appear in the text as **[PENDING READ: ...]**. LaTeX only at submission.

| # | Section | What it must say | Source | Can write now? |
|---|---|---|---|---|
| I | Introduction | Vision-based formation without communication; leader loss is common; base paper assumes continuous visibility; gap; contributions (3–4 bullets, only those we can prove or show) | `docs/gap_statement.md` | **Yes, first draft** (contributions stay placeholders until proved) |
| II | Related work | Four lines: intermittent-measurement estimation (B1c, B2, B7); closed-loop tracking with intermittent visibility (B4); vision-based formation with dropouts (A7, B6, base paper); closed-loop control of one quadrotor with intermittent measurements (B9, B11–B13); vision–UWB fusion and communication (C1, C2, C8, C9); UWB direction finding (C3a, C7), range-only limits (C4) | Reading notes, §6 of the review file | **Yes**, for papers already read; others added as read |
| III | Problem formulation | Quadrotor model eq. (1), virtual camera and image moments eqs. (2)–(5) [Paper]; visibility signal (switching visible/hidden) [Ours]; IMU, UWB range and UWB direction (with bias) measurement models [Ours, D44]; assumptions (leader acceleration bound, dwell times); control objective | Base paper, `docs/equation_map.md`, Phase 1 code | **Yes** for the base-paper part; sensor models after Phase 2 design |
| IV | Estimator | Base observer while visible [Paper]; predictor + UWB range and direction while hidden, prediction early / direction later [Ours, D45]; camera-based calibration of the direction bias while visible [Ours, D45]; switching and reset rules | Phase 2 | No (Phase 2) |
| V | Controller | Base paper's input-constrained off-policy RL controller, now fed by the switched estimate [Paper + Ours]; cascade (D34) | Phase 1 + Phase 2 | Partly (summary of the base controller) |
| VI | Stability analysis | Theorem: minimum visible time only → formation error bounded for any hidden length, bound ≈ min(prediction drift, distance × direction error); remark why probing does not help; lemmas for visible and hidden modes; resolves C1 and C4 | Phase 2 theory | No (Phase 2) |
| VII | Simulation | Setup (base paper's case study + occlusion model), baselines (always visible; frozen estimate; camera-only prediction = what A7's Kalman bridging does; **tuned Kalman filter fusing camera + UWB + IMU, constant-acceleration and constant-velocity models (D72, maths note 6)**; ours without bias calibration), direction noise/bias sweeps, gap-length sweeps, 30 held-out seeds, Wilcoxon + Holm statistics | Phase 3 | No |
| VIII | Conclusion | Summary, limits (UWB direction accuracy and non-line-of-sight, simulation only), future work (Gazebo/PX4, hardware, multiple leaders) | End | No |

## Points to mention in the paper and the presentation

A running list of what must appear in the journal paper (Sec. VII unless noted) and in the thesis or progress
presentation. Each point names where its evidence lives. Fill in [X] only from `docs/results_register.md`.

| # | Point | Paper section / slide | Evidence | Status |
|---|---|---|---|---|
| P1 | **Comparison with a tuned Kalman filter** that fuses the same camera, UWB and IMU data (kf: constant-acceleration model; kf_cv: constant-velocity model), process noise tuned on held-out tuning seeds with the same budget as our method. Answers the reviewer question "why not a Kalman filter?". Say that the KF has no closed-loop guarantee for arbitrary gap lengths, while ours does (Theorems 1, 2, 2'). Report the result honestly, also where the KF wins | VII (baselines table, main statistics table); slide "Baselines" + "Results" | maths note 6; D72; results register (after the runs) | Building (2026-12-01) |
| P2 | The 'predict' baseline is what the closest related work (A7) does during dropouts: a constant-velocity Kalman prediction with no measurement | VII baselines; II related work | note 6 §1; literature review F6 | Ready |
| P3 | Faithful reproduction of the base paper first (Phase 1), so improvements are measured against the real baseline | VII setup; slide "Reproduction" | research log Phase 1 summary | Ready |
| P4 | Statistics: 30 held-out seeds (100–129), tuning on seeds 0–4 only; paired Wilcoxon, Holm correction, rank-biserial effect size; McNemar for divergence | VII; slide "Method of evaluation" | D62, `scripts/stat_tests.py` | Ready |
| P5 | Simulation only (Python model, then Gazebo + PX4 SITL); exact camera in the main runs, camera-noise check later (K-c) | VIII limits; slide "Limitations" | results register §7 | Camera noise: later (user, 2026-12-01) |

## Writing order

1. Section III (base-paper part): we know it exactly from Phase 1; fixes the notation for everything else.
2. Section II: from the reading notes, while the overlap check finishes.
3. Section I: after II, using the gap statement.
4. Sections IV–VI: as Phase 2 produces the method and the proof.
5. Section VII and the abstract: last.

## Status

| Section | Status | File |
|---|---|---|
| I | Draft 2 (2026-11-25, D44–D46); contributions are placeholders; two [CITE] markers for background | `paper/01_introduction.md` |
| II | Draft 2 (2026-11-25); read papers only; [PENDING READ] for B3, B7, C10–C12, D1, D2, thread A candidates; C3 argument written, wording for the user to confirm | `paper/02_related_work.md` |
| III | Draft 2 (2026-11-25); III-A to III-E from the base paper; III-F to III-H (visibility, range (8), direction (9), Remark 3, Problem 1) provisional | `paper/03_problem_formulation.md` |
| IV–VIII | Stubs listed in `paper/00_front_matter.md` | — |
