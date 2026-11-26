# Paper draft — front matter

Target: IEEE Transactions on Cybernetics (D36). Format: Markdown (D42). Started 2026-11-24.

Conventions in all paper files:
- Math in `$...$` / `$$...$$` (renders in the VS Code Markdown preview).
- Citations as `[Key]`; every key is listed in [references.md](references.md), which holds only Verified entries
  of `docs/literature_review.md` (rule 6).
- Drafting markers (remove before submission): **[TODO: ...]** work still to do; **[CITE: ...]** a claim that
  needs a verified and read source; **[PENDING READ: ...]** a paper found but not yet Verified + Read, never cited.
- Internal labels as HTML comments: `<!-- [Paper] eq. (n) -->` = base paper and its equation number, `[Eng]`,
  `[Ours]`, `[Derived]`.

## Title (working; choose at the end)

Occlusion-Resilient Multi-Modal Perception for Vision-Based Quadrotor Formation Control

**Authors:** [TODO: names and affiliations]

## Abstract

[TODO: write last, after the results.]

**Index Terms:** formation control, quadrotors, visual servoing, intermittent measurements, sensor fusion,
ultra-wideband (UWB), angle of arrival.

## Sections

| # | Section | File | Status |
|---|---|---|---|
| I | Introduction | [01_introduction.md](01_introduction.md) | Draft 2 (D44–D46) |
| II | Related Work | [02_related_work.md](02_related_work.md) | Draft 2 (D44–D46) |
| III | Problem Formulation | [03_problem_formulation.md](03_problem_formulation.md) | Draft 2 (D44, D45) |
| IV | Estimator Design | — | [TODO: Phase 2] |
| V | Controller | — | [TODO: Phase 1 + 2] |
| VI | Stability Analysis | — | [TODO: Phase 2, checks C1, C4] |
| VII | Simulation Results | — | [TODO: Phase 3] |
| VIII | Conclusion | — | [TODO: end] |
