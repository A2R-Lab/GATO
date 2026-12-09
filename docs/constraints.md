# Constraint layer

Reference for the row-group constraint API on `gato.BSQP`. Each entry gives what the call
does, its arguments and its default. The studies behind the defaults are summarized under
[Measured basis](#measured-basis) and kept in full in the
[measurement records](constraint_studies.md).

Call `enable_limit_*` first and append other groups after it (`add_lin_u_rows`,
`enable_u_cone`, `add_fc_box`, `add_fc_cone`, `add_contact_pos_rows`,
`enable_ee_terminal_equality`, `enable_collision`). The order is enforced. Enabling a
mechanism reinstalls the three limit groups.

| Mechanism | What it does |
|---|---|
| `telemetry` | Reports violations and changes nothing |
| `barrier` | Relaxed log barrier in the cost, soft |
| `admm` | OSQP-style projection loop inside each SQP iteration, approximately hard |
| `al` | PHR augmented Lagrangian. The outer loop is repeated warm-started solves, so pass `xu_warm` |

The [cost menu](cost_menu.md) also offers barrier activations on any term's feature value,
per knot. Those are cost terms, with no multipliers, no projection and no feasibility
telemetry. They compose with the row groups: the limit barriers of the tracking objective
stay in force under a menu, and any row group can be active with any menu.

## Mechanism comparison example

![Constraint mechanisms on one Indy7 pick-and-place scenario](assets/constraint-mechanisms.png)

Example 12 runs one development scenario (Indy7, seed 1, scenario 0, step
reference) under all four mechanisms at N16, N32 and N64. All twelve runs
reach three goals. ADMM reduces the sampled peak velocity to 1.01 to 1.02
times its limit, versus 1.97 to 2.20 without enforcement. This is one scenario,
not a population result or a safety certificate. Torque is the recorded
controller command; velocity is sampled at control ticks. The planner panel
uses a symmetric log scale with a linear region below 1e-3 rad/s.

[Figure data](data/constraint-mechanisms-2026-10-18.json) were collected on
source `cf605df`, with fixed simulation pacing. The figure and JSON omit solve
timings; task completion times in the JSON are simulated durations.

```bash
python examples/12_constraint_mechanisms.py --plot mechanisms.png --json mechanisms.json
```

## `set_admm_linsys(mode)`

Linear solver of the ADMM inner loop, `"pcg"` (default) or `"bdsv_factor"`. It affects ADMM
solves only.

- `"pcg"` runs a warm-started PCG solve in every ADMM iteration.
- `"bdsv_factor"` factors the Schur matrix once per SQP iteration, since it is constant
  within the loop, and back-solves in every ADMM iteration.

The two give the same iterates up to the linear-solve tolerance. PCG is the faster choice at
32 knots and leaves transient box violations two to three times higher. From 64 knots the
factorization is faster on the mean and on the worst case
([timing](#current-default-timing-on-october-19)).

`MPCController` chooses by horizon: PCG below `gato.linsys_autotune.ADMM_FACTOR_MIN_N` = 64
knots and the factorization from there. `admm_linsys="pcg"` or `"bdsv_factor"` pins one.
`admm_linsys="auto"` with `admm_threshold` switches per tick on the prediction error, as
`linsys="auto"` does: a cold tick runs the factorization and a warm tick PCG.
`StepResult.admm_linsys` reports the choice, and `tools/autotune_linsys.py --admm` fits the
threshold in a quiet window.

## `set_admm_exit(eps_abs, eps_rel, check_every)`

Residual early exit of the ADMM inner loop. It is off by default (`eps_abs = eps_rel = 0`),
and the loop then runs the fixed budget of `enable_limit_admm(iters)` bit for bit. With a
tolerance the budget becomes a cap. Each batch entry stops after the first inner iteration
whose linear solve converged and that passes, for every ADMM row group g,

    r_prim_g <= eps_abs + eps_rel * max|z_g|
    r_dual_g <= eps_abs + eps_rel * rho_g * max|z_g|

The test is per group because the rows of one group share units. Requiring a converged
linear solve (PCG below its iteration cap, or a valid factor) keeps an inexact inner solve
from reading as a fixed point.

The test runs on the device, so entries exit at their own iteration without a host
synchronization. The host stops launching once every entry has exited, and it looks every
`check_every` inner iterations (0 never looks). The iterates do not depend on `check_every`.
`stats.admm_iters` and `stats.admm_linsys_iters` report the inner iterations run and the
linear-solve work.

Use `eps_rel = 1e-2`. Within ten iterations the inner loop approaches its fixed point to
about 1e-2 relative, so a tighter tolerance runs the whole budget without better
enforcement. On Indy7 and iiwa14 figure-8s with a binding velocity box, the exit at 1e-2
runs 2.6 to 3.1 inner iterations per tick and is 1.4 to 2.4 times faster than the fixed
budget at unchanged row violation, for about 0.01 m of tracking at 64 knots
([record](constraint_studies.md#admm-residual-exit-set_admm_exit)).

## `set_exact_hessian(on)`

Toggle the SO-SQP stage-Hessian PSD projection for subsequent solves.

Per-TASK feature: wins on EE-terminal tasks, neutral-to-worse on
full-rank joint-terminal ones (numpy prototype study).
Raises if the module was built without -DGATO_EXACT_HESSIAN=ON.

Constraint-mechanism pairing (measured): exact pairs with AL, not ADMM
(R2 2026-07-30: un-parks AL-cone both plants; admm_ee diverges). The
2026-08-01 ADMM-fold cells extend the rule: exact x cone-ADMM parks
BOTH plants (track 0.67-0.78 vs 0.02-0.03 GN) and exact x
collision-ADMM parks iiwa14; the one healthy pairing is indy7
collision-ADMM (parity with GN, tighter inner residual). Don't
combine exact with ADMM row groups by default.

## `set_cost_curvature(on)`

Add the exact curvature of the end-effector position term before the same
stage-block projection. The tracking cost's Hessian is Gauss-Newton,
`w J^T J` for the term `0.5 w |p(q) - p_des|^2`; the switch adds the
residual-weighted second derivative of the frame position, the sum over the
three coordinates of `w (p_r - p_des_r)` times GRiD's generated kinematic
Hessian of the frame (pinocchio's LOCAL_WORLD_ALIGNED convention; the
position rows are `d^2 p / dq^2` on a fixed base). The term is indefinite
in general, so it lives on the exact-Hessian path and runs the projection
and the direct linear solver like `set_exact_hessian`; the two switches are
independent (`exact_hessian` is the dynamics curvature `lambda^T d2F`,
`cost_curvature` the cost's). Gate: `test_exact_hessian.py`, every Q block
of a held trajectory against the projection of the device Gauss-Newton block
plus the term computed from central differences of pinocchio's frame
Jacobian, running knots at `q_cost` and the terminal knot at `N_cost`.

Scope and limits: the tracking objective's end-effector position term only.
The cost menu composes Gauss-Newton terms and refuses the switch (and the
switch refuses a menu); the orientation term stays Gauss-Newton on both paths
(its exact curvature needs the second derivative of the rotation through the
log map, which GRiD does not emit); the stage block's x-u cross terms are
still dropped after the projection. Near the target the residual is small
and the term vanishes, which is why Gauss-Newton serves closed-loop tracking;
the switch matters when the residual is large, a reach across the workspace
or the first ticks after a target jump. Task-level benefit is not measured
here: the receipt attests the numbers, a quiet window the effect.

## `enable_limit_telemetry()`

Install the canonical limit row-groups (position/velocity/torque boxes
from the URDF limit tables) in TELEMETRY mode: every solve() reports each
group's true violation of the returned trajectory in
``stats.row_{max,sum}_violation`` (group order BOX_Q, BOX_QD, BOX_U).
Telemetry never touches the solver path; trajectories are bit-identical
with it on or off. Part of the constraint row-group layer (CL-0).

## `enable_limit_barrier(mu, delta)`

Bind the limit row-groups to the RELAXED log-barrier mechanism: a
C² barrier with bounded Hessian (quadratic extension within ``delta``
of a bound) folded into the KKT cost and merit; infeasible-start safe,
the constraint layer's soft prior mode. Additive to grid_plant's own
clamped log barriers; zero q_lim/vel_lim/ctrl_lim_cost for a clean
comparison. Telemetry (stats.row_*_violation) stays on.

## `enable_limit_admm(rho, iters)`

Binds the three limit groups to ADMM projection, an OSQP-style inner loop inside each SQP
iteration. This is the approximately hard mechanism.

| Argument | Meaning | Default |
|---|---|---|
| `rho` | One ADMM penalty for the three boxes, fixed within a solve | 0.01 |
| `rho_q`, `rho_qd`, `rho_u` | Separate penalties for the position, velocity and torque rows. `set_row_group_rho(g, rho)` changes one group later | unset |
| `iters` | Inner iterations per SQP iteration: a fixed budget, or a cap once the residual exit is on | 10 |
| `eps_abs`, `eps_rel`, `check_every` | The residual exit of `set_admm_exit` | off |

Choose each penalty at the scale of its block of the cost Hessian. A penalty of 1 or more on
the torque rows swamps a control weight near 1e-6 and freezes the controls at the warm
start. One penalty of 0.01 for all three boxes holds a binding velocity box, but it
regularizes the torques 5,000 times harder than the control cost, and a feasible figure-8
then tracks 25 to 65% worse.

`MPCController` installs these rows itself on a fixed-base arm whose solver has none
(`limits=None`), with penalties 0.1, 0.03 and 1e-5 on the position, velocity and torque
rows, a cap of 10, the residual exit at `eps_rel` 1e-2 and the inner solver chosen by
horizon. A solver the caller configured is left as it is, `limits="off"` installs nothing,
and a raw `BSQP` never installs rows. Example 09 runs the default against the fixed budget
and against telemetry.

Row multipliers warm-start across solves and `reset_dual()` clears them. Equality rows
(`lo == hi`) restart every solve, because a warm multiplier on a row the plan cannot reach
integrates the violation without bound. `stats.admm_r_prim` and `stats.admm_r_dual` report
the residuals.

Plan over at least 32 knots at a 10 ms step. With 16 knots or fewer the plan cannot brake in
time, and the simulated velocity overshot a 1 rad/s box by 10 to 19%.

On 3,200 fresh closed-loop episodes with the Indy7 and iiwa14, the default tracked a
figure-8 on which no limit binds within 1% of the unconstrained controller at 64 knots. On
a step-reference pick-and-place it held the simulated velocity at the limit at the 90th
percentile (0.97 to 1.00 of it) with at most 0.1% of control periods over, against 1.96 to
2.87 unconstrained. These are sampled closed-loop results. The mechanism reduces limit
violations and does not guarantee a feasible trajectory: on the FR3, Gen3 and UR5e the
default still commanded a torque above its limit in 6 to 14 of 100 pick-and-place episodes
([new arm holdout](#new-arm-holdout-on-october-18)).

Two controller options add margin without changing the default.
`limits_kw={"u_scale": s}` shrinks the planner's torque box to `s` times the URDF effort
limits. `limits_kw={"u_clip": True}` projects the applied command onto the effort box after
the solve and reports it in `StepResult.u_clipped`.

## `enable_limit_al(rho)`

Bind the limit row-groups to the PHR augmented-Lagrangian mechanism:
hinge-activated grad/GN-Hessian and C¹ AL value folded into the KKT
cost and merit, with the outer dual update
``lam <- max(0, lam + rho*violation)`` run ONCE per solve on the final
trajectory (equality rows ``lo == hi`` always active); warm-started
repeat solves are the outer loop, so feasibility converges across MPC
steps. The update is gated on TRUE-violation acceptance (feasible or
strictly improved), so a stalled primal freezes the duals instead of
drifting. ``rho`` is fixed per enable; duals persist across solves
(reset_dual() zeroes them). Violation is honestly telemetry-reported;
``get_row_duals()`` exposes the multipliers. While active, solves use
the direct (bdsv) linear solver and freeze trust-region rho
adaptation, both required for outer convergence (measured; see
bsqp.cuh dispatch comments). REQUIRES the trust-region floor
(constructor rho > 0, the default): f32 bdsv on an unregularized
Schur system returns garbage steps (R1). R1 default rho=1.0: the
fold lands rho on ACTIVE rows whose natural Hessian scale is tiny
(qd rows ~1e-4): rho >= 10 makes the f32 factor error large enough
that closed-loop MPC destabilizes on tight-limit plants (measured:
iiwa14 pickplace spins at 100 rad/s at rho=100, final 5mm at
rho=1). Higher rho = tighter transients; raise it only within the
f32 ceiling (rho ~ 1e4 x the block's natural Hessian scale).

## `enable_ee_terminal_equality(target, rho)`

Append an EE terminal-position equality row-group: the returned
trajectory's final-knot EE position is constrained to ``target`` (xyz,
``lo == hi``). The first non-selection row kind, evaluated by
on-device FK, in the SOLVER's EE frame (``ee_pos(q, frame="solver")``,
the same frame the tracking cost optimizes; see ee_pos for the
frame-offset caveat). Mechanism follows the current mode: AL when
enable_limit_al() is active (always-active equality, signed
multiplier in lam_hi), ADMM when enable_limit_admm() is active
(linearized inner-loop projection: z pins to target, y accumulates
the equality multiplier), telemetry-only reporting otherwise. Call
AFTER enable_limit_*; mechanism enables reinstall the canonical
groups and drop appended ones. R1 binding ruling: ADMM binding measured
best for closed-loop MPC (2mm finals at rho=10); AL binding works at
SOFT rho (al rho=1, ee rho=1: ~5mm finals); at rho=100 the equality
multiplier winds up through the f32 factor error and diverges.

## `set_row_group_bounds(g, lo, hi)`

Override group ``g``'s interval bounds (arrays of n_rows each).
``lo == hi`` rows become always-active equalities under AL. ADMM's
auxiliary state reinitializes on the next solve (re-clip).

## `set_row_group_soft(g, sigma)`

Soft/slack toggle (TurboMPC delta_xi) for group ``g``: sigma > 0
makes its rows ELASTIC: transient violation is traded against the
elastic weight instead of forced to zero. AL: L1 slack, the
effective multiplier saturates at sigma (the outer update caps
|lam| <= sigma; the principled lambda-cap for conflict regimes).
ADMM: quadratic slack, smoothed z-projection (slope
rho/(rho+sigma) past a bound; sigma -> inf recovers the hard clamp).
sigma = 0 restores the exact hard path. Telemetry always reports
the TRUE violation, slack notwithstanding.

## `set_admm_merit(on)`

R1 ablation toggle: include the AL-form ADMM constraint value
y'(g - z) + (rho/2)|g - z|^2 (current row state) in the line-search
merit. v1 ADMM's merit is tracking-only, so the line search rejects
steps that trade tracking for feasibility (measured: closed-loop MPC
parks in conservative basins). Off by default; the exact v1
semantics; only read while ADMM mode is active.

⚠ R2 measured (2026-07-30): ON + a CONFLICTED cone group DIVERGES
(NaN merit, violation blowup to 1e4..1e14 on 3/4 press-family cells);
on feasible cells it merely matches OFF. Keep OFF unless the
constraint set is known feasible-along-the-path.

## `set_admm_rho_adaptation(on)`

OSQP-style ADMM rho adaptation (opt-in; default OFF = bitwise
pre-adaptation path). One per-solve SCALAR multiplier on top of every
ADMM group's rho baseline (the bound per-group ratios, cone u-block
0.01 vs collision Q-block 1.0+, are preserved), updated once per SQP
iteration from the inner loop's final residuals: adapt when
r_prim/r_dual is imbalanced by >5x, step by sqrt(ratio), clamp to
[1e-2, 1e2] (OSQP's rule). The dual form is unscaled, so rho changes
need no y-rescaling; the rho*G'G fold refreshes each SQP iteration.
The scale persists across solves (warm rho, like the (z, y) dual warm
start); toggling resets it to 1. Telemetry: get_admm_rho_scale().

MEASURED (2026-08-01 recovery cells, both plants): a clear WIN on
collision/Q-block rows: pillars at the bound cc_rho=1.0 tightens
iiwa14 cc_viol_max 0.021 -> 0.0031 (beats even the static 5.0
binding's 0.0099) and halves indy7's mean violation at flat tracking,
inner residual ~5x tighter. Do NOT enable on CONFLICTED cone cells:
an irreducible primal residual reads as "under-penalized", the rule
adapts UP away from the sharp 0.01 u-block pocket, and the
fixed-budget loop destabilizes (press_mild cone@1.0 got worse, not
recovered). Rule of thumb: adapt where the imbalance is a SCALE
problem (state-block rows), keep the bound static rho where the
constraint fights the task.

## `add_lin_u_rows(C, d, lo, hi, mech, rho, delta, sigma, cone, knot_lo, knot_hi, admm_iters, equilibrate, normalize)`

Append a LIN_U row-group: m rows ``g = C @ u + d`` on the control
block (C shape (m, nu), FROZEN at a host-chosen configuration; the
cross-term audit's contact-frame rule for config-dependent maps).

``cone=True`` binds SECOND-ORDER-CONE semantics to the row vector
(row 0 = axis t, rows 1.. = x-bar; feasible iff ||x-bar|| <= t;
lo/hi unused): ADMM z-update = SOC projection (``admm_soc``), AL =
conic PHR (dual vector projected onto K each outer update; hard-only),
barrier = relaxed barrier on the margin t - ||x-bar||. ``cone=False``
keeps interval semantics on the mapped rows (lo/hi required); the
pyramid-facet path.

``mech`` is "telemetry" | "barrier" | "admm" | "al" (None = follow the
active enable_limit_* mode). Mixing mechanisms across groups composes
(e.g. AL boxes + ADMM cone). Call AFTER enable_limit_*; mechanism
enables reinstall the canonical groups and drop appended ones.
``rho`` defaults per mechanism, BOUND by the R2 round (2026-07-30,
measured): admm 0.01 (sharp optimum on
the feasible cone cell; 0.002 and 0.05 both park the closed loop),
al 1.0 (enforces in the stationary/hard regime; NO al rho tracks AND
enforces on transient cells; prefer admm there), barrier 3e-3 (soft
fallback; 1e-2 parks). The rho-scale law applies: the fold lands
rho * C^T C on the R block, so scale rho DOWN by ||C||^2 when the map
is large. Telemetry reports the cone margin violation
max(0, ||x-bar|| - t) (interval rows: interval violation).

``equilibrate=True`` (interval rows only) rescales each row of
(C, d, lo, hi) by 1/||C_i||_2 at enable time, an exact
reformulation (same feasible set) that puts the group's rho on
unit-norm rows (the TinyMPC-style normalization; the manual
rho-scale-law correction becomes automatic). Rejected for cone
rows: an SOC couples its rows, so per-row scaling would change
the cone; cone rows are instead normalized as a WHOLE map (below).

``normalize=True`` (cone rows only): scale the whole (C, d) uniformly
by 1/||C||_2 before install. An SOC is invariant under uniform positive
scaling, so the feasible set is untouched, but the admm/al fold lands
rho * C^T C on the R block, so a large map (e.g. pinv(J^T) with
||C|| ~ 1/sigma_min(J) ~ 6) silently over-regularizes the controls at
the bound-default rho (measured 2026-08-09: 2x tracking loss on the
wipe task's frozen-pinv cone). The R2 rho defaults are for unit-norm
maps; this makes that the installed contract. get_row_groups() returns
the NORMALIZED map. Pass normalize=False to install verbatim.

## `add_fc_box(lo, hi, slots)`

Box rows on contact-force slots (GATO_CONTACT_FORCES builds only):
selection LIN_U rows on control columns n_actuated+slots. ``slots``
indexes into the fc block (default: all n_fc slots); lo/hi broadcast.
Pin the wrench torque rows of a point contact with
``add_fc_box(0, 0, slots=range(3))`` (wrench layout is [n; f]); on
multi-contact plants address a frame's block with
``solver.fc_slots(frame, "n"|"f")`` (frame = index or baked name from
``solver.contact_frames``; go2 bakes the four ``*_foot_joint`` frames).
Extra kwargs go to add_lin_u_rows (mech/rho/knot range/...). ⚠ Like every
appended row group the default mechanism is TELEMETRY (unless an
``enable_limit_*`` set one); pass ``mech="al"`` (or "admm") for an
enforced pin; the standing gates pin the moment rows with AL.

## `enable_u_cone(C, d, mech, rho, form, facets, facet_scale)`

Cone constraint on a mapped control quantity g = C @ u + d
(CL-2 demo surface: e.g. an EE contact-force friction cone with
C = S @ pinv(J(q).T), rows [mu*f_n; f_t1; f_t2], frozen at q).

form="soc": exact second-order cone via add_lin_u_rows(cone=True).
form="pyramid": m must be 3; the cone is replaced by ``facets``
one-sided linear rows h_j = cos(th_j) g1 + sin(th_j) g2 - s*g0 <= 0
riding the ordinary interval machinery (any mechanism, slack toggle
included). facet_scale="inscribed" (s = cos(pi/facets), conservative:
facet-feasible => cone-feasible) or "circumscribed" (s = 1, outer
approximation). Returns the appended group index.

## `set_collision_environment(spheres, capsules, cuboids, planes)`

Upload the runtime obstacle set for the COLLISION clearance rows
(CL-2). Lists of tuples, one per obstacle (all in world frame, meters):

- spheres: (x, y, z, r)
- capsules: (ax, ay, az, bx, by, bz, r): segment endpoints + radius
- cuboids: (cx, cy, cz, ux, uy, uz, hu, vx, vy, vz, hv, wx, wy, wz, hw)
  an oriented box: center, then 3 (unit axis, half-extent) pairs
- planes: (nx, ny, nz, d): half-space n·p >= d, n a UNIT normal
  pointing into FREE space (ground floor at z0: (0, 0, 1, z0))

Deep-copied to the device; callable between solves. An empty
environment makes every clearance +1e30 (rows inert).

## `enable_collision(mech, margin, rho, delta, sigma, knot_lo, admm_iters)`

Append THE collision clearance group (one max): per-sphere rows
d_i(q_k) >= margin over knots [knot_lo, N], d_i the signed clearance of
collision sphere i (baked at codegen, ``collision_res``) to the
nearest obstacle from set_collision_environment (call that FIRST).
The covering spheres are already conservative (inflated by the
spherizer), so margin is extra safety on top.

``mech``: "admm" (linearized one-sided intervals in the inner loop;
the transient/MPC recommendation, mirroring the R2 cone verdict; AL
under-enforces on transient avoidance even at rho 5), "al" (PHR
hinge; +L1 elastic via sigma>0), "barrier" (soft), or "telemetry"
(report-only). None follows the active enable_limit_* mode.

rho defaults: admm 1.0, BOUND by the 2b pillars round (2026-07-30):
clearance rows fold onto the Q block (natural scale O(q_cost)), so
the admm rho pocket is WIDE AND FLAT, unlike the cone's sharp
u-block pocket at 0.01; violation drops monotonically over rho
0.01..5.0 at flat tracking cost (indy7 2.7mm / iiwa14 21mm sphere-
margin violation at 1.0; 5.0 strictly clears both). Raise toward 5
for strict clearance; the rho-scale law applies per target block.
al 1.0 / barrier 3e-3 as elsewhere.
knot_lo >= 1 always: x_0 is data; a start pose in collision would
make knot-0 rows unsatisfiable (the R1 windup lesson).

Telemetry group slot: the clearance group's {max, sum} true violation
rides `stats.row_{max,sum}_violation` at the group's index (get_row_groups() order) at this group's index (see get_row_groups).
Call AFTER enable_limit_* (mechanism enables reinstall the canonical
groups, dropping appended ones).

## `add_contact_pos_rows(targets, lo, hi, mech, rho, delta, sigma, knot_lo, knot_hi, admm_iters)`

CONTACT_POS row-group (CL-4 §1.3, 2026-09-26): for every baked contact frame f
(`contact_frames`: the go2 feet, an arm's EE) and every knot k of
`[knot_lo, knot_hi)` three rows `g = p_f(q_k) - tgt_k[f]`, the world position
of the contact ORIGIN (the point the fc wrench acts about) from on-device FK
over GRiD's `contact_frame_positions[_gradient]` surface, with the interval
`lo <= g <= hi` on the RESIDUAL. Defaults `lo = hi = 0` pin the frames to their
targets (an equality per knot); `lo = clearance, hi = inf` on a z row (the
others masked off) is a swing clearance. `targets` is `(N, n_rows)`,
`(n_frames, 3)` or `(n_rows,)` (broadcast over knots; None = zeros = the raw
position). Unlike the terminal-only EE row, these fold at EVERY active knot
(the dense J^T J Gauss-Newton term on the tangent q block, like the collision
rows; ADMM linearizes per knot in its inner loop). The per-knot target table
(`get_row_groups()[g]["tgt"]`, `set_row_group_targets`) lets one group hold a
different point per knot: a foothold frozen at touchdown, a swing curve.
Mask (knot, foot) rows with `set_row_group_mask`; knot 0 is the measured state,
so leave it masked off unless the target IS the measured foot position (the
AL multiplier would otherwise wind up on rows no step can change, the
limit-box lesson). Mechanism defaults follow `enable_collision` (the rows fold
onto the Q block: admm rho 1.0, al rho 1.0; the go2 foot gates run AL rho 1e3, GaitProgrammer defaults to the loop-stable 100).
Returns the group index.

Measured (2026-09-26). The AL outer loop converges/freezes after the first
solve on these rows, so they act as PENALTIES; rho sets the residual: on the
gentle indy7 scenario (tracking = stay, target 2 cm up) |p - tgt| is 2.3 cm at
rho 10, 1.3 cm at rho 100, 0.8 mm at rho 1e3 (the terminal `EE_POS` AL row does
not move the EE at all there); ADMM projects per inner iteration and reaches the
same at rho ~1e2. The telemetry residual at the measured state equals pinocchio's
frame position to < 2e-4 (f32 FK); on go2 fc the feet stay < 1 mm under a lateral
imu goal and a solver-only foot lift (FR +3 cm from knot 4, wrench pinned, fn on
three feet) reaches ~3 cm at AL rho 1e3 with the stance feet held < 1 cm. The
merit's row term is exact against the duals and residuals (zero-dual and dual
checks agree to 1e-6). CLOSED LOOP (open work): the stiffness the rows
need to hold feet within mm breaks the loop's SQP; on the static stand with
stance rows AL rho 1e3 rejects every line-search step on 26/150 ticks and the base
sags 4 cm, every ADMM variant collapses, AL rho 100 keeps the stand with a 1.8 cm
residual. Two fixes landed since: the solver bumps the trust-region rho x100 on a
non-PD direct factor (the f32 Cholesky failure the stiff rows cause; settings.h
`NON_PD_RHO_FACTOR`), and the programmer re-anchors stance targets to the measured feet
every tick; the static stand with stance rows now holds (`test_fc_mpc_stands_with_foot_rows`).
These are horizon-local targets: the measured feet may accumulate world-frame
drift while the model's residual stays small. The standing gate separately bounds
measured horizontal drift to 3 cm; it does not establish a no-slip locomotion gate.
Lifting a foot is still open: without a support-polygon base plan the model tilts and the
diagonal foot rises; S2 (weight shift) / S3 (lift-a-foot) closed-loop gates are not shipped.

## `set_row_group_targets(g, targets)`

Per-knot target table of a CONTACT_POS group (`(N, n_rows)`, `(n_frames, 3)` or
`(n_rows,)`); ADMM z/y re-initialize on the next solve because the residual
moved. `GaitProgrammer.apply(t, q)` writes it every tick (stance targets
re-anchored to measured feet, future touchdown targets at planned landings, and
swing targets along `GaitSchedule.swing_curve`).

## Measured basis

Each study below is summarized in a few sentences. The full protocol, tables and raw-data
links are in the [measurement records](constraint_studies.md).

### Default penalties on October 16

The per-box penalties 0.1, 0.03 and 1e-5 with the exit at 1e-2 were chosen on a development
set of 20 scenarios per task and arm, then run once, without retuning, on 100 fresh
scenarios per task and arm at 32 and 64 knots (3,200 episodes, Indy7 and iiwa14). The
closed-loop numbers under `enable_limit_admm` are that holdout.
[Record](constraint_studies.md#admm-limit-rows-enable_limit_admm).

### Current default timing on October 19

Native solve time of the default on a quiet RTX 5090 at batch 1 with one SQP iteration per
tick, medians over the Indy7 and iiwa14 with and without disturbances: 0.25 to 0.34 ms at
32 knots against 0.17 to 0.18 ms unconstrained, and 0.98 to 1.30 ms at 64 knots against
0.31 to 0.33 ms. [Record](constraint_studies.md#current-default-timing-on-october-19).

### New arm holdout on October 18

FR3, Gen3 and UR5e at 64 knots, 100 fresh scenarios per task and arm, unchanged defaults.
All 1,200 pick-and-place episodes reach their three goals inside the position box. The
default commands a torque above its limit in 14 (FR3), 10 (Gen3) and 6 (UR5e) of 100
episodes, and Gen3 exceeds a velocity limit in 4. [Record](constraint_studies.md#new-arm-holdout-on-october-18).

### Torque saturation development comparison

Clipping the applied torque to the effort limit at every 1 ms plant step keeps all 120
pick-and-place episodes reaching their goals, with a completion delay of at most 0.02 s.
The clamp acted in 12 FR3 scenarios and one UR5e scenario. It does not enforce velocity
limits. [Record](constraint_studies.md#torque-saturation-development-comparison).

### Sustained Gen3 actuator derating

A plant capped below the nominal effort limit while the planner assumes the nominal one.
Five quarter-torque cases and all six tenth-torque cases abort, and the half-torque cases
that finish include a fourfold velocity excursion. Clipping is not a feasibility guarantee
under a derated actuator. [Record](constraint_studies.md#sustained-gen3-actuator-derating).

### Velocity prediction diagnosis

Two effects separate a plan inside its velocity box from its simulated execution. One is
the dynamics defect of a one-iteration plan (0.67 of a 0.68 rad/s gap in the worst holdout
case). The other is the planner's 10 ms velocity update against the plant's 1 ms RK4 step
(0.127 rad/s in a development case). [Record](constraint_studies.md#velocity-prediction-diagnosis).

### Dynamics-defect policy on October 21

`SolverParams.defect_telemetry` reports the dynamics defect of the returned plan, and
`defect_exit` stops the SQP loop once it is within a tolerance. As a candidate default (a
cap of four iterations, exit at 1e-2) it trimmed the worst torque excess on the FR3 and
Gen3 but put more episodes at the torque limit on the FR3 and UR5e. No default moved and
both ship as options. [Record](constraint_studies.md#dynamics-defect-policy-on-october-21).

### Derated planner torque box on October 21

`u_scale` 0.8 on a clipped plant removes most saturation events and the Gen3 velocity
excursion that follows a clipped command (worst 1.668 to 1.046 of the limit), at unchanged
tracking and completion. The default stays at 1 because the margin costs planner authority.
[Record](constraint_studies.md#derated-planner-torque-box-on-october-21).

### Torque enforcement development set on October 23

Five ways of closing the torque excess on the FR3, Gen3 and UR5e. Projecting the command
(`u_clip`) removes the excess by construction and ships as an option. Forty inner
iterations converge the torque rows at four times the solve time. A torque penalty of 1e-4
reaches the same violation at no cost in time and went to a fresh holdout.
[Record](constraint_studies.md#torque-enforcement-development-set-on-october-23).

### The rho_u 1e-4 candidate on a fresh holdout (November 4, 2026)

The torque penalty of 1e-4 lowers the peak commanded torque on pick-and-place but loses
velocity enforcement where the box binds (iiwa14 velocity maximum 1.08 to 1.19 of the
limit). The candidate is closed and the default stays at 1e-5.
[Record](constraint_studies.md#the-rho_u-1e-4-candidate-on-a-fresh-holdout-november-4-2026).
