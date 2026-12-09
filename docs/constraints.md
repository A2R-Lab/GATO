# Constraints

A row group is a set of rows `lo <= g(x, u) <= hi` bound to one mechanism. A solver holds
up to eight groups: the three limit groups from the URDF (joint position, velocity and
torque) once a mechanism is enabled, and appended groups in the remaining slots.

| Mechanism | Enable | Behavior |
|---|---|---|
| telemetry | `enable_limit_telemetry()` | Reports the violation of the returned plan. The solve is bit-identical with it on or off |
| barrier | `enable_limit_barrier(mu, delta)` | Relaxed log barrier in the cost. Soft, and safe from an infeasible start |
| ADMM | `enable_limit_admm(rho, iters)` | Projection loop inside each SQP iteration. Approximately hard, and the choice for closed-loop control |
| augmented Lagrangian | `enable_limit_al(rho)` | Multipliers updated once per solve, so feasibility converges over warm-started solves |

Rules that hold for every group:

- Call `enable_limit_*` first and append other groups after it. The order is enforced,
  because enabling a mechanism reinstalls the limit groups and drops appended ones.
- An appended group follows the active limit mechanism unless its `mech` argument names
  another, and mechanisms mix across groups. With no mechanism enabled an appended group
  only reports.
- `rho` in these calls is a row penalty. It is not `SolverParams.rho`, the solver's
  regularization, which defaults to 0.01.
- A penalty `rho` lands `rho CᵀC` on the Hessian block its rows touch. Choose it at that
  block's scale, and divide by `‖C‖²` when the map is large.
- Knot 0 is the measured state, so state rows start at knot 1. Control rows start at knot 0,
  because the first control is a decision.
- `stats.row_max_violation` and `stats.row_sum_violation` give the true violation per group
  and batch entry. `get_row_groups()`, `get_row_duals()` and `get_admm_state()` expose the
  rest.
- No mechanism guarantees a feasible trajectory. Read the violations and check the simulated
  motion.

## Mechanism comparison example

![Constraint mechanisms on one Indy7 pick-and-place scenario](assets/constraint-mechanisms.png)

Example 12 runs one Indy7 pick-and-place scenario with a step reference under the four
mechanisms at 16, 32 and 64 knots. All twelve runs reach their three goals. ADMM holds the
sampled peak velocity at 1.01 to 1.02 times its limit, against 1.97 to 2.20 without
enforcement. This is one scenario, not a population result.

```bash
python examples/12_constraint_mechanisms.py --plot mechanisms.png --json mechanisms.json
```

## Joint limits

### `enable_limit_admm(rho, iters)`

An OSQP-style inner loop inside each SQP iteration.

| Argument | Meaning | Default |
|---|---|---|
| `rho` | One penalty for the three boxes | 0.01 |
| `rho_q`, `rho_qd`, `rho_u` | Separate penalties for the position, velocity and torque rows | unset |
| `iters` | Inner iterations per SQP iteration: a fixed budget, or a cap once the residual exit is on | 10 |
| `eps_abs`, `eps_rel`, `check_every` | The residual exit of `set_admm_exit` | off |

Give each box a penalty at the scale of its Hessian block. One penalty of 0.01 for all three
holds a binding velocity box but over-regularizes the torques, and a feasible development
figure-8 then tracked 25 to 65% worse. A penalty of 1 or more on the torque rows freezes the
controls at the warm start.

`MPCController` installs these rows itself on a fixed-base arm whose solver has none, with
penalties 0.1, 0.03 and 1e-5 on the position, velocity and torque rows, a cap of 10 and the
residual exit at `eps_rel` 1e-2. A solver the caller configured is left as it is,
`limits="off"` installs nothing, and a raw `BSQP` never installs rows.

With these defaults on 100 fresh scenarios per task on the Indy7 and iiwa14, a
step-reference pick-and-place held the simulated velocity at its limit at the 90th
percentile, against two to three times the limit unconstrained. On a figure-8 on which no
limit binds, the median tracking error at 64 knots was 0.0770 m against 0.0762 m
unconstrained on the Indy7, and 0.0422 m against 0.0417 m on the iiwa14. On the FR3, Gen3
and UR5e at 64 knots the default still commanded a torque above its limit in 14, 10 and 6
of 100 pick-and-place episodes.

In these tests a horizon under 32 knots at a 10 ms step could not brake in time.

<a id="torque-saturation-development-comparison"></a>
Two controller options add margin. `limits_kw={"u_scale": s}` shrinks the planner's torque
box to `s` times the URDF effort limits. `limits_kw={"u_clip": True}` projects the applied
command onto the effort box after the solve and reports it in `StepResult.u_clipped`.

Row multipliers warm-start across solves and `reset_dual()` clears them. Equality rows
restart every solve.

### `set_admm_exit(eps_abs, eps_rel, check_every)`

Residual early exit of the ADMM inner loop, off by default. With a tolerance, each batch
entry stops after the first inner iteration whose linear solve converged and that passes, for
every ADMM group g,

    r_prim_g <= eps_abs + eps_rel * max|z_g|
    r_dual_g <= eps_abs + eps_rel * rho_g * max|z_g|

`eps_rel = 1e-2` is the tested setting. On the tested arms the inner loop did not get closer
than that within ten iterations, so a tighter tolerance spent the whole budget without
better enforcement. The test runs on the
device, and the host looks every `check_every` inner iterations to stop launching.
`stats.admm_iters` and `stats.admm_linsys_iters` report the work.

### `set_admm_linsys(mode)`

Linear solver of the ADMM inner loop. `"pcg"` runs a warm-started PCG solve per inner
iteration. `"bdsv_factor"` factors the Schur matrix once per SQP iteration and back-solves
per inner iteration. On the Indy7 and iiwa14, PCG was faster at 32 knots and the
factorization at 64, where it also bounded the worst case. `MPCController` chooses by
horizon (the factorization from 64 knots),
and `admm_linsys="auto"` switches per tick on the prediction error.

### `enable_limit_al(rho)`

PHR augmented Lagrangian with `rho` = 1 by default. The multiplier update runs once per solve
on the returned plan and only when the violation is feasible or improved, so warm-started
repeat solves are the outer loop. While it is active the solve uses the direct linear solver
and holds the solver's regularization fixed, and `SolverParams.rho` must be positive. Keep
the row penalty near 1 on the limit boxes. At 10 or more the single-precision factorization
error destabilized closed-loop control on the tested arms with tight limits.

### `enable_limit_barrier(mu, delta)`

A relaxed log barrier with a quadratic extension within `delta` of a bound, added to the
plant's own limit barriers. Set `q_lim_cost`, `vel_lim_cost` and `ctrl_lim_cost` to zero for
a clean comparison.

## Appended groups

### `add_lin_u_rows(C, d, lo, hi, ...)`

Interval rows `lo <= C u + d <= hi` on the control, with `C` of shape (m, nu) fixed at a
configuration the caller chooses. `knot_lo` and `knot_hi` window the rows over the horizon.
`equilibrate=True` rescales each row to unit norm, which leaves the feasible set unchanged.
Default penalties are 0.01 for ADMM, 1.0 for the augmented Lagrangian and 3e-3 for the
barrier.

### `enable_u_cone(C, d, mech, rho, form, facets, facet_scale)`

A cone `‖g[1:]‖ <= g[0]` on `g = C u + d`, for example a friction cone on the contact force
mapped through `pinv(J(q)ᵀ)`. `form="soc"` is the exact second-order cone. `form="pyramid"`
replaces it with `facets` linear interval rows, inscribed (conservative) or circumscribed.
The exact cone divides `C` and `d` by the spectral norm of `C` unless `normalize=False`. The
pyramid is not normalized. Use ADMM for a cone that binds during motion.
The augmented Lagrangian enforces it only near a stationary contact.

### `add_fc_box(lo, hi, slots)` and `add_fc_cone(frame, mu)`

Box rows and a friction cone on the contact-wrench slots of a contact-force module.
`solver.fc_slots(frame, "n"|"f")` gives the moment or force half of a frame's wrench. An
omitted `mech` follows the active limit mechanism. On a solver with none enabled the rows
only report, so pass `mech="al"` or `"admm"` to enforce them.

### `enable_ee_terminal_equality(target, rho)`

Pins the tool position of the last knot to `target` under the active limit mechanism, ADMM
or the augmented Lagrangian. On a solver with no mechanism enabled it only reports the
error, so enable one first. A tested ADMM reach with `rho` 10 ended about 2 mm from the
target. Under the augmented Lagrangian keep `rho` near 1.

### `set_collision_environment(...)` and `enable_collision(mech, margin, rho, ...)`

`set_collision_environment(spheres, capsules, cuboids, planes)` uploads the obstacles in the
world frame, in metres, and may be called between solves:

- spheres `(x, y, z, r)`
- capsules `(ax, ay, az, bx, by, bz, r)`
- cuboids: centre, then three (unit axis, half extent) pairs
- planes `(nx, ny, nz, d)`, the half space `n·p >= d` with a unit normal into free space

`enable_collision` then adds one row per robot sphere and knot, `d_i(q_k) >= margin`, with
`d_i` the signed clearance to the nearest obstacle and a default margin of 2 cm. The spheres
are generated with the robot and already cover its links conservatively. Use ADMM, with
`rho` 1.0 by default and up to 5 for strict clearance.

### `add_contact_pos_rows(targets, lo, hi, mech, rho, ...)`

Three rows per baked contact frame and knot on the residual `p_f(q_k) - target_k`. The
defaults `lo = hi = 0` pin the frame, an interval gives a Cartesian band, and a one-sided z
row is a swing clearance. `targets` is (N, rows), (frames, 3) or (rows,).
`set_row_group_targets(g, targets)` moves the targets and `set_row_group_mask(g, mask)`
selects rows per knot. Under the augmented Lagrangian these rows act as penalties and `rho`
sets the residual: on a stationary Indy7 with the row target displaced by 2 cm it was 2.3 cm
at 10 and 0.8 mm at 1e3, and ADMM reached the same near 1e2. Rows that stiff can make the
single-precision factorization fail. The solver then raises its regularization and retries.

## Adjusting a group

| Call | Effect |
|---|---|
| `set_row_group_bounds(g, lo, hi)` | New interval bounds. `lo == hi` is an equality |
| `set_row_group_rho(g, rho)` | New penalty for one group |
| `set_row_group_soft(g, sigma)` | Makes the rows elastic with weight `sigma`. Zero restores the hard rows. The reported violation stays the true one |
| `set_admm_rho_adaptation(on)` | OSQP's residual-balancing rule on one scale shared by the ADMM groups. It helps rows on the state block, such as collision. Leave it off for a cone that conflicts with the task |
| `set_admm_merit(on)` | Adds the ADMM constraint value to the line-search merit. Leave it off unless the constraint set is feasible along the path |

## Exact Hessian

`set_exact_hessian(on)` adds the dynamics curvature to the stage Hessian and projects it to
positive semidefinite. It needs the `eh` module variant and uses the direct linear solver.
It helps tasks with a terminal tool target and is neutral or worse on joint-space targets.
Pair it with the augmented Lagrangian, not with ADMM row groups.

`set_cost_curvature(on)` adds the exact curvature of the tool position term on the same
path. It matters when the residual is large, as on a reach across the workspace, and it
refuses a cost menu.
