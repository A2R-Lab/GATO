# Conventions

This page states what an integration depends on: frames, limits, cost semantics, the solve
and controller calls, and which parts of the API are stable. The tested scope is in
[feature status](status.md).

## Check your model first

Before closing a loop against your own simulator, check that it models the same robot. The
reference table is `test/dynamics_fingerprint.json` in the repository, so run this from a
source checkout:

```python
import gato.fingerprint as fp
res = fp.check(my_qdd_fn, "iiwa14")   # my_qdd_fn(q, qd, u) -> qdd, no GPU needed
print(fp.report(res))                  # inertia-response ratio per joint
```

A ratio away from 1 means the two models disagree about that joint's effective inertia. A
controller tuned across that disagreement misbehaves in ways that look like a solver fault.
A simulator that models rotor inertia shows up here. Register the robot with
`joint_armature=` so both sides carry it.

## Frames, gravity and limits

- The tool frame is the URDF `ee_frame`, including the origin of its fixed joint.
  `BSQP.ee_pos(q)` returns the point the cost tracks. It needs Pinocchio.
- Gravity is -9.81 along world z.
- The limit barriers and the [limit rows](constraints.md) use the URDF limits shrunk by 0.1
  on each side, in the units of each table (rad, rad/s, N m). A reference inside the URDF
  limits can sit outside them, and a reported row violation is measured against the shrunk
  box.
- A side without a bound is unbounded: a continuous joint, the coordinates of a planar base,
  or a missing `lower`, `upper`, `velocity` or `effort`. A continuous joint is one angle and
  does not wrap.
- The barrier weights default to 0.01 on position and zero on velocity and torque, so a raw
  `BSQP` does not enforce torque limits. Add [limit rows](constraints.md), and clamp the
  applied torque on hardware in any case.

## Cost

The tracking objective is a quadratic on the tool position (`q_cost`, and `N_cost` at the
last knot), on joint velocity (`qd_cost`) and on torque (`u_cost`), plus the limit barriers.
Joint positions carry no cost unless the posture anchor is on.

- `set_q_pos_cost(w)` with `set_q_nom(q)` adds `0.5 w ‖q - q_nom‖²` per knot. Its Hessian
  acts at zero posture error too and regularizes the rank-3 tool Hessian, so anchored solves
  converge deeper.
- `set_u_cost_vec` takes one weight per actuated joint (12 on the Go2). `set_q_pos_cost`
  with an array takes one per stored configuration coordinate (19 on the Go2).
- `debug_setup_kkt` returns the assembled blocks, for checking a cost claim directly.
- The [cost menu](cost_menu.md) replaces this objective with up to eight terms. While a menu
  is on, the setters above raise.

## Solve interface

`gato.SolverParams` is the one configuration object, a frozen dataclass with `.replace()`.
`BSQP(model_path, batch_size, N, dt, params=...)` also takes its fields as keywords. The
defaults are the one-iteration real-time setting (`max_sqp_iters=1`).

`solve(x, reference, xu_warm=None)` takes arrays with a leading batch dimension. A plan is
`[x_0, u_0, x_1, u_1, ..., x_{N-1}]`, of length `N (nx + nu) - nu`. The reference holds six
values per knot: the tool target in metres in the world frame, then three reserved slots left
at zero.

- The solver keeps no trajectory. `xu_warm=None` starts from a hold at `x`. Pass the last
  `SolveResult.xu` to warm-start. Your arrays are never modified.
- The solver does keep multipliers, ADMM state and the adapted trust-region weight.
  `reset_dual()`, `reset_rho()` and `reset()` clear them.
- The measured state is a hard initial condition.
- Solves are bit-deterministic. A solve under a time budget is deterministic given the number
  of iterations it ran, and that number depends on the clock. Batch entries do not exchange
  data, but the batch runs its SQP iterations together, so a stopping test or a time budget
  applies to the batch as a whole.

<a id="host-and-device-replay-on-october-20"></a>
Arrays may be NumPy, PyTorch or JAX, and the result is the same kind. A contiguous float32
CUDA tensor is read in place, any other is converted on the device first, and `xu` returns
on the device through DLPack, bit-identical to the host path. Residency gives
interoperability and avoids host copies. Do not expect lower call latency from it. Calls use
the default CUDA stream. The JAX path waits for its inputs, and PyTorch work on another
stream must be synchronized by the caller.

`MPCController.step` on CUDA inputs keeps its warm start on the device. The same resident
sequence is available on the solver: `hold_warm` or `set_warm`, then `solve_warm` and
`shift_warm`, with `get_warm` to inspect. A device warm start must live on the solver's
device. It is used as given apart from its knot-0 state: on a floating base the host path
replaces warm-start knots whose base quaternion is degenerate by the measured state, and the
device path does not.

`SolverParams.linsys` is `"pcg"`, `"bdsv"` (a direct block Cholesky) or `"bdsv_first"`. Left
unset on a raw `BSQP`, a fixed base uses PCG below 256 knots and the direct solve from 256,
and a floating base uses the direct solve. Where PCG does not fit the device's shared memory
(`BSQP.pcg_ok` is False) the direct solve runs at every horizon, and an explicit PCG request
raises.

The linear solver that runs is not always the one requested. The first of these rules that
applies decides:

1. If any ADMM group is active, the ADMM inner solver runs and `linsys` is not read, also
   when an augmented-Lagrangian group, the exact Hessian or the cost curvature is active
   beside it. The inner solver is the one of
   [`set_admm_linsys`](constraints.md#set_admm_linsysmode). On a raw `BSQP` it is PCG by
   default, and the factored direct solve where PCG does not fit the device.
2. Otherwise an augmented-Lagrangian group, the exact Hessian or the cost curvature runs the
   direct solve whatever `linsys` says.
3. Otherwise the requested `linsys` runs.

`MPCController` writes both settings on the solver it is given. With `linsys=None` on a
fixed base below 256 knots it runs the per-step policy `"auto"`: PCG, and one direct solve on
a cold step, judged by the prediction error or a PCG solve that hit its cap. With
`admm_linsys=None` it picks the ADMM inner solver by horizon, PCG below 64 knots and the
factored direct solve from 64. An explicit argument comes before a tuned entry for the
`task_tag`, which comes before these defaults, and a device where PCG does not fit runs the
direct solves and refuses a PCG request. Pass both arguments to keep a choice made on the
solver. On a fixed-base arm the controller installs ADMM limit rows by default, so there
rule 1 applies.

`stats.linsys` reports the requested mode, not the solver that ran.

The control width is the module's `nu`. On a contact-force module it includes the wrench
slots, so read the applied control with `SolveResult.u0()` or `control_at(k)`. The
integrator is the module's too: trapezoidal on a fixed base, semi-implicit Euler on a
floating base, RK4 in the `rk4` variant. `BSQP.integrator` names it and `sim_forward` runs
it. Compare a plan against `sim_forward`, not against another simulator's step.

`result.stats.kkt_converged[b]` is 1 when the linear system's initial residual was already
below a fixed 1e-6, which is not `pcg_tol`. That is a stationarity test of the linearized
problem, and it stays 0 while any ADMM group is active. It tests neither the dynamics defect nor the row
violations. `stats.defect` reports the defect when `defect_telemetry` is on,
`stats.row_max_violation` the row violations, and `gato.certificate.certify` checks the row
residuals and, given multipliers, their signs and complementarity. None of these certifies
the nonlinear problem.

## Controller step

`MPCController.step(x, reference)` runs one solve from the measured state, warm-started from
the previous plan shifted by one knot, and returns a `StepResult`. Call it once per `dt` and
advance the reference window by one knot per call. `u` is the actuated
control to apply, `solve` the raw result, and `limits` and `row_viol` the mechanism in force
and the plan's violation per row group.

On a fixed-base arm whose solver has no row groups, the controller installs the URDF limit
rows under ADMM ([defaults](constraints.md#enable_limit_admmrho-iters)). `limits="off"`
installs nothing and leaves existing rows alone. `"admm"`, `"barrier"`, `"al"` and
`"telemetry"` choose a mechanism. Simulators do not clamp torque by default, and actuator
limits on hardware remain the caller's.

`step(x, reference, budget_s=...)` starts another SQP iteration only while the time spent
plus that iteration's predicted cost fits the budget. At least one iteration always runs and
the check is at iteration boundaries, so a call can overrun: neither host work nor the cost
of the running iteration is bounded. It is not a hard deadline, and it has an effect only
with `max_sqp_iters` above 1. `iterations`, `budget_hit` and `wall_s` report what happened.

## Floating base

The state is `[p; quaternion xyzw; q_joints; v]` and each knot's tangent is
`[v_lin; omega; dq_joints; dv]`. The dynamics defect at a knot is GRiD's state difference
between the stepped state and its successor, with the logarithm on the base, and the row is
normalized by the successor's difference Jacobian `D_2`. `BSQP.get_lambda()` returns the
multipliers of the last linearization in these row coordinates, shape (B, N + 2, 2 nv),
with the first and last slots unused. The covector of the raw defect is
`-solve(D_2ᵀ, lambda)` at the same anchors.

On a contact-force module `BSQP.contact_frames` lists the baked frames and
`fc_slots(frame, "n"|"f")` gives a frame's six wrench slots or one half. The wrenches are
world-aligned about the frame origin. They are the model's account of contact, not commands.

## C++/CUDA interface

`BSQP<T>` in `gato/bsqp/bsqp.cuh` is the header-only solver that the Python class wraps. Its
constructor takes the numerical parameters of `SolverParams` explicitly. Its cost and
constraint calls mirror the Python ones on host pointers, some under another name
(`add_lin_u_group` for `add_lin_u_rows`). `solve(d_xu, ProblemInputs)` works on device
pointers you own:
`d_x_s_batch` (B, nx), `d_reference_traj_batch` (B, 6N) and the plan in the Python layout,
warm start in and solution out. Plant, horizon and variant are compile-time (`KNOT_POINTS`,
`GATO_PLANT_NAME`, `GATO_PLANT_HEADER`). `python -m gato.paths --robot R --N N` prints the
include directories, defines and flags, and
[`examples/cpp/batched_solve.cu`](../examples/cpp/batched_solve.cu) is a complete program.
`set_time_budget_us` sets the time budget (0 turns it off). `ProblemInputs` and `SQPStats`,
which lists what a solve reports, are in `gato/types.cuh`. A variant build adds one define,
which `python -m gato.paths --robot R --N N --variant V` prints with the rest.

```sh
cmake -S examples/cpp -B build-cpp -DGATO_ROBOT=indy7 -DGATO_N=32
cmake --build build-cpp && ./build-cpp/batched_solve
```

The class, `ProblemInputs`, `SQPStats`, the three defines and the array layouts are stable.
Private members and everything under `gato/bsqp/kernels/` are not.

## API stability

Stable, with changes announced in the changelog:

- `SolverParams`, `BSQP` with its cost and constraint calls, `SolveResult`, `SolverStats`
- `MPCController`, `StepResult`, `MPCPolicy` with `TrajectoryReference` and `GoalReference`
- `gato.build`, `gato.register_robot`, `gato.available`, `gato.robot_info`,
  `gato.fingerprint` and the module naming `bsqpN{N}_{plant}[_fc|_eh|_rk4]`
- `MPC_GATO` and `gato.worlds`, the simulation drivers of the paper figures
- `ForceEstimator` and `ForceHypothesisBatch`

Experimental, and free to change:

- `IdentifiedWrenchSampler`, the batch-one wrench identifier and `CEMForceEstimator`
- Go2 gait scheduling (`GaitSchedule`, `GaitProgrammer`)
- `gato.linsys_autotune`, `gato.certificate` and `ArmTrackEnv`

To report a discrepancy, open an issue with the URDF, the module name
(`gato.module_name(plant, N, variant)`), the `SolverParams` and a replayable `.npz` of the
state, reference and warm start.
