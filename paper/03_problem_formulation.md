# III. Problem Formulation

<!-- Draft 2, 2026-11-25 (D44, D45: UWB direction (9), Remark 3, Problem 1 revised). III-A to III-E restate the model of the base paper [Paper]; equation numbers in comments
are the base paper's, checked against docs/equation_map.md (transcribed from the PDF). III-F to III-H are [Ours]
and provisional until the Phase 2 design is fixed. Equation numbers (1)-(9) below are this paper's own. -->

We consider a leader quadrotor, indexed by $i$, and a follower quadrotor, indexed by $j$, that keeps a prescribed
position relative to the leader using an onboard monocular camera. Several followers can track the same leader;
each follower solves the same problem with its own sensors, so we describe a single leader–follower pair. No data
are exchanged between the vehicles. Sections III-B to III-E summarize the model and observer of [Yi2026], which we
adopt without change; Sections III-F to III-H add intermittent visibility of the leader and the sensors that the
follower uses while the leader is hidden.

## A. Notation

$\|\cdot\|$ is the Euclidean norm, $I_n$ the $n\times n$ identity matrix, $e_3=[0,0,1]^T$, and
$\mathrm{sk}(a)$ the skew-symmetric matrix with $\mathrm{sk}(a)b=a\times b$. The inertial frame is
$\mathcal F_e$, with its third axis pointing downward, and $\mathcal F_{b,j}$ is the body frame of vehicle $j$.
For a vector $\rho$ and $\epsilon>0$, $\mathrm{sat}(\rho,\epsilon)$ acts elementwise as
$\rho_k/\max(|\rho_k|,\epsilon)$. For an estimate $\hat x$ of $x$, $\tilde x = x-\hat x$.

## B. Quadrotor Model

<!-- [Paper] eq. (1) -->
Each quadrotor $j$ is modelled as a rigid body [Yi2026]:

$$
\dot p_j = v_j,\qquad m_j\dot v_j = -f_{Tj}R_je_3 + m_jge_3,\qquad
\dot R_j = R_j\,\mathrm{sk}(\omega_j),\qquad J_j\dot\omega_j = -\omega_j\times J_j\omega_j + f_{\tau j}
\tag{1}
$$

where $p_j,v_j\in\mathbb R^3$ are the position and velocity in $\mathcal F_e$, $R_j\in SO(3)$ is the rotation
from $\mathcal F_{b,j}$ to $\mathcal F_e$, $\omega_j\in\mathbb R^3$ is the body angular velocity, $m_j$ and $J_j$
are the mass and inertia matrix, $g$ is the gravitational acceleration, $f_{Tj}\ge0$ is the total thrust, and
$f_{\tau j}\in\mathbb R^3$ is the body torque. The same model holds for the leader with index $i$.

## C. Visual Features

<!-- [Paper] Sec. II, eqs. (2)-(4); virtual camera frame -->
The follower carries a camera whose optical axis is the first body axis. The leader carries a spherical marker
with centre $q_i=p_i+h_i$, where $h_i$ is a known offset. Following [Yi2026], the image is expressed in a virtual
camera frame that moves with the follower but whose axes stay parallel to those of $\mathcal F_e$, so that the
follower's rotation does not appear in the image dynamics. In this frame the marker centre is

$$
{}^vq_{ij} = q_i-p_j = [x_{ij},\,y_{ij},\,z_{ij}]^T,\qquad {}^v\dot q_{ij} = v_{ij} := v_i-v_j,
\tag{2}
$$

with depth $x_{ij}>0$. A point $[x,y,z]^T$ of the virtual frame projects onto the virtual image plane at
$u=\lambda_jy/x$, $n=\lambda_jz/x$, where $\lambda_j$ is the focal length; for the marker centre this gives
$u_{ij}=\lambda_jy_{ij}/x_{ij}$ and $n_{ij}=\lambda_jz_{ij}/x_{ij}$. Let $m^{pq}_{ij}=\iint u^pn^q\,du\,dn$ be
the moments of the marker's image and $a_{ij}=m^{00}_{ij}$ its area. The image feature is

$$
s_{ij} = \begin{bmatrix} s_{xij}\\ s_{yij}\\ s_{zij}\end{bmatrix}
= \begin{bmatrix} \sqrt{a^*_{ij}/a_{ij}}\\ s_{xij}\,m^{10}_{ij}/(\lambda_ja_{ij})\\ s_{xij}\,m^{01}_{ij}/(\lambda_ja_{ij})\end{bmatrix},
\tag{3}
$$

where $a^*_{ij}$ is the image area at the desired depth $x^*_{ij}$. The feature obeys
$\dot s_{ij}=v_{ij}/x^*_{ij}$ [Yi2026].¹ With the desired feature $s^*_{ij}$, which encodes the formation
offset, the formation error is

$$
e_{ij} = s_{ij}-s^*_{ij}.
\tag{4}
$$

¹ <!-- [Derived] docs/equation_map.md Sec. 2, ambiguity A8 --> This relation follows when the image of the sphere
is approximated by a disc centred on the projected centre, which gives $s_{ij}\approx{}^vq_{ij}/x^*_{ij}$; it is
exact as the ratio of marker radius to depth tends to zero.

## D. Leader–Follower Dynamics

<!-- [Paper] eq. (5); thrust vector as defined in Sec. IV of the base paper -->
Define the follower's thrust vector $\mu_j=f_{Tj}R_je_3$. From (1)–(4),

$$
\dot e_{ij} = \frac{v_{ij}}{x^*_{ij}},\qquad \dot v_{ij} = -ge_3 + \frac{\mu_j}{m_j} + \dot v_i .
\tag{5}
$$

The leader's acceleration $\dot v_i$ is not known to the follower and acts as a disturbance.

> **Assumption 1.** <!-- [Paper] eq. (5): ||dv_i/dt|| <= zeta_i, zeta_i unknown --> The leader's acceleration is
> bounded, $\|\dot v_i(t)\|\le\zeta_i$ for all $t\ge0$, where the bound $\zeta_i$ exists but is not known to the
> follower.

The thrust vector is limited: $\mu_j\in\Omega_{\mu j}=\{\mu\in\mathbb R^3:\|\mu\|\le\beta_j\}$ with
$\beta_j>0$. It is realized by an inner attitude loop with bounded torque, as in [Yi2026]; we return to the
cascade in Section V.

## E. Velocity Observer Under Continuous Visibility

<!-- [Paper] eqs. (6)-(9), Theorem 1 -->
The relative velocity $v_{ij}$ is not measured. The base paper estimates it with the adaptive observer

$$
\begin{aligned}
\dot{\hat e}_{ij} &= \hat v_{ij}/x^*_{ij} + \alpha_{ij}\tilde e_{ij},\\
\dot{\hat v}_{ij} &= -ge_3 + \mu_j/m_j + \bar\zeta_{ij} - \tilde e_{ij}/x^*_{ij} + \kappa_{ij}\rho_{ij},\\
\bar\zeta_{ij} &= \hat\zeta_{ij}\,\mathrm{sat}(\rho_{ij},\epsilon_{ij}),\qquad
\dot{\hat\zeta}_{ij} = x^*_{ij}\|\rho_{ij}\|,
\end{aligned}
\tag{6}
$$

with $\rho_{ij}=\dot{\tilde e}_{ij}+\alpha_{ij}\tilde e_{ij}$ and gains $\alpha_{ij},\kappa_{ij},\epsilon_{ij}>0$.
The term $\bar\zeta_{ij}$ compensates the unknown leader acceleration with an adaptive amplitude
$\hat\zeta_{ij}$. Theorem 1 of [Yi2026] shows, with the Lyapunov function
$L_o=\tfrac12\|\tilde e_{ij}\|^2+\tfrac12\|\tilde v_{ij}\|^2+\tfrac12\tilde\zeta_{ij}^2$, that the estimation
errors converge when $\alpha_{ij}\kappa_{ij}>1/x^*_{ij}$.

<!-- Our note (check C1): because of the boundary layer epsilon, convergence is to a neighbourhood of zero, not
exact exponential convergence. Phase 2 must state the precise property used in Section VI. -->

> **Remark 1.** <!-- [Derived] docs/equation_map.md Sec. 4, item 4 (ambiguity A4) --> Substituting the first line
> of (6) gives $\rho_{ij}=\dot e_{ij}-\hat v_{ij}/x^*_{ij}$. The observer is therefore driven by the measured
> feature error and its time derivative. The controller of [Yi2026] uses the state
> $\delta_j=[e_{ij}^T,\hat v_{ij}^T]^T$, which also contains the measured error. When the leader is not visible,
> neither the observer nor the controller has the input it is designed for. This is the situation addressed in
> this paper.

## F. Intermittent Visibility

<!-- [Ours] provisional -->
The leader can be hidden from the follower's camera by obstacles or other vehicles, can leave the field of view,
or can be missed by the detector. We do not model the cause. We describe visibility by a piecewise-constant,
right-continuous signal $\sigma_j:[0,\infty)\to\{0,1\}$, where $\sigma_j(t)=1$ when the feature $s_{ij}(t)$ is
available and $\sigma_j(t)=0$ when it is not. Let $t_0=0<t_1<t_2<\cdots$ be the switching times of $\sigma_j$.
The lengths of the visible intervals are denoted $T^s_k$ and those of the hidden intervals $T^u_k$. The camera
thus provides

$$
y^c_{ij}(t) = \begin{cases} e_{ij}(t), & \sigma_j(t)=1,\\ \text{none}, & \sigma_j(t)=0. \end{cases}
\tag{7}
$$

The conditions on $T^s_k$ and $T^u_k$ under which the formation remains stable are not assumed in advance;
deriving them is one of the results of Section VI.

## G. Onboard Sensors Used While the Leader Is Hidden

<!-- [Ours] provisional; sensor set fixed by D40, amended by D44 (UWB direction added) -->
*Inertial measurement unit.* The follower knows its own attitude $R_j$ and thrust vector $\mu_j$ from its
inertial measurement unit (IMU) and its own commands. The base model already relies on these quantities: $R_j$
defines the virtual camera frame and $\mu_j$ enters (6). **[TODO: Phase 2 — state exactly which IMU outputs the
predictor uses, and their noise model.]**

*UWB ranging.* The follower measures its distance to the leader with an ultra-wideband (UWB) radio:

$$
d_{ij}(t_\ell) = \|{}^vq_{ij}(t_\ell)\| + \nu_{ij}(t_\ell),\qquad |\nu_{ij}|\le\bar\nu_{ij},
\tag{8}
$$

at sampling times $t_\ell$, independent of $\sigma_j$, with bounded noise $\nu_{ij}$.
<!-- [Eng, placeholder] UWB antenna placed at the marker centre; real offset and noise model to be fixed in Phase 2
(C1 of the review gives realistic UWB accuracy figures). -->
**[TODO: antenna placement, noise model and sampling rate (Phase 2).]** The radio exchanges ranging packets with
the leader, but no state information of either vehicle; the leader's responder plays the same role as its
spherical marker (Section II-D).

> **Remark 2.** <!-- [Derived] from s ~ vq/x* (footnote 1). Ties to review check C4. --> With the approximation
> $s_{ij}\approx{}^vq_{ij}/x^*_{ij}$, (8) reads $d_{ij}\approx x^*_{ij}\|e_{ij}+s^*_{ij}\|+\nu_{ij}$. The range
> thus measures the norm of the feature vector, that is, the distance along the line of sight to the leader, but
> a single range carries no information about the direction of the line of sight: a sideways displacement
> $\delta_\perp$ of the leader changes the range only by about $\|\delta_\perp\|^2/(2\|{}^vq_{ij}\|)$. This is
> why the follower also measures the direction.

*UWB direction.* <!-- [Ours] provisional; D44 (sensor set amends D40), D45 (bias calibration) --> The follower
carries a UWB antenna array (or several UWB antennas) fixed to its body, which measures the direction of arrival
of the leader's signal. Let $\ell_{ij}={}^vq_{ij}/\|{}^vq_{ij}\|$ be the true line of sight. The measured unit
vector, expressed in the virtual camera frame, is

$$
b_{ij}(t_\ell) = R_j\,\exp\!\big(\mathrm{sk}(\phi^b_{ij}+\phi^n_{ij}(t_\ell))\big)\,R_j^T\,\ell_{ij}(t_\ell),
\qquad \|\phi^n_{ij}\|\le\bar\phi^n_{ij},
\tag{9}
$$

where $\phi^b_{ij}\in\mathbb R^3$ is an unknown bias, expressed in the follower's body frame (antenna
calibration, multipath), and $\phi^n_{ij}$ is bounded noise; only the components of $\phi$ orthogonal to
$\ell_{ij}$ affect $b_{ij}$. Like the range, (9) is available whether or not the leader is visible.
**[TODO: Phase 2 — whether the bias is modelled as constant, slowly varying or direction-dependent; the
array's usable cone (best within about ±45° in reported hardware); sampling rate.]**

> **Remark 3.** <!-- [Derived] small-angle geometry; quick study (Eng), not a paper result --> With a direction
> error of angle $\theta$, the position $d_{ij}b_{ij}$ built from (8) and (9) is off sideways by about
> $\|{}^vq_{ij}\|\tan\theta$, for example 1 m at a distance of 4 m and $\theta=15^\circ$. This error does not grow
> with the length of a hidden interval, unlike the error of a prediction, which grows with the leader's unknown
> acceleration; but at the start of a hidden interval the prediction is usually the more accurate of the two.
> While the leader is visible, the camera gives $\ell_{ij}$ (up to its own small noise), so the bias
> $\phi^b_{ij}$ can be estimated by comparing (9) with the camera's line of sight.

## H. Problem Statement

<!-- [Ours] provisional wording (D44, D45); to be made precise when the Phase 2 theorem is fixed -->
> **Problem 1.** For the leader–follower pair (1)–(5) under Assumption 1, with camera measurements (7) available
> only when $\sigma_j(t)=1$, and with the follower's own IMU, the UWB range (8) and the UWB direction (9)
> available at all times, design an estimator of $(e_{ij},v_{ij})$ and of the direction bias $\phi^b_{ij}$, and a
> controller $\mu_j\in\Omega_{\mu j}$, such that, without any exchange of data between the vehicles,
>
> 1. the estimation and formation errors remain bounded across visible and hidden intervals and are ultimately
>    bounded, under a condition on the lengths $T^s_k$ of the visible intervals only, with no upper limit on
>    the lengths $T^u_k$ of the hidden intervals; and
> 2. the ultimate bound is given explicitly in terms of the leader's acceleration bound, the direction noise
>    $\bar\phi^n_{ij}$, the residual bias after calibration and the range noise $\bar\nu_{ij}$.

**[TODO: keep "no upper limit on $T^u_k$" only if the theorem proves it; otherwise state the dwell-time
conditions that are proved.]**
