# Conventions

What an integration depends on: frames, limits, cost semantics, the solve and controller
calls, and which parts of the API are stable. The tested scope is in
[feature status](status.md).

## Check your model first

Before closing a loop against your own simulator, check that it models the same robot:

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
  `BSQP.ee_pos(q)` returns the point the cost tracks.
- Gravity is -9.81 along world z.
- The limit barriers use the URDF limits shrunk by 0.1 on each side, in the units of each
  table (rad, rad/s, N m). A reference inside the URDF limits can sit outside the barrier's.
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
values per knot, the tool target followed by three zeros.

- The solver keeps no trajectory. `xu_warm=None` starts from a hold at `x`. Pass the last
  `SolveResult.xu` to warm-start. Your arrays are never modified.
- The solver does keep multipliers, ADMM state and the adapted trust-region weight.
  `reset_dual()`, `reset_rho()` and `reset()` clear them.
- The measured state is a hard initial condition.
- Solves are bit-deterministic and batch entries are independent.

Arrays may be NumPy, PyTorch or JAX, and the result is the same kind. CUDA tensors are read
in place and `xu` returns on the device through DLPack, bit-identical to the host path.
Residency gives interoperability and avoids host copies. It did not reduce call latency in
our measurements, where a PyTorch call took 1.0 to 1.4 times the NumPy call and a JAX call
1.4 to 3.5 times. Calls use the default CUDA stream, so synchronize PyTorch work on other
streams first.

`SolverParams.linsys` is `"pcg"`, `"bdsv"` (a direct block Cholesky) or `"bdsv_first"`. Left
unset, a fixed base uses PCG below 256 knots and the direct solve from 256, and a floating
base uses the direct solve. `MPCController(linsys="auto")` picks per step: a cold step, by
prediction error or a PCG solve that hit its cap, takes one direct solve. Where PCG does not
fit the device's shared memory (`BSQP.pcg_ok` is False) the direct solve runs at every
horizon.

The control width is the module's `nu`. On a contact-force module it includes the wrench
slots, so read the applied control with `SolveResult.u0()` or `control_at(k)`. The
integrator is the module's too: trapezoidal on a fixed base, semi-implicit Euler on a
floating base, RK4 in the `rk4` variant. `BSQP.integrator` names it and `sim_forward` runs
it. Compare a plan against `sim_forward`, not against another simulator's step.

`SolveResult.converged` is 1 when the linear system's initial residual was already below the
linear solver's tolerance. That is a stationarity test of the linearized problem. It tests
neither the dynamics defect nor the row violations. Read `stats.defect` (with
`defect_telemetry`), `stats.row_max_violation` and `gato.certificate` for those.

## Controller step

`MPCController.step(x, reference)` runs one solve from the measured state, warm-started from
the previous plan shifted by one knot, and returns a `StepResult`. `u` is the actuated
control to apply, `solve` the raw result, and `limits` and `row_viol` the mechanism in force
and the plan's violation per row group.

On a fixed-base arm whose solver has no row groups, the controller installs the URDF limit
rows under ADMM ([defaults](constraints.md#enable_limit_admmrho-iters)). `limits="off"`
installs nothing and leaves existing rows alone. `"admm"`, `"barrier"`, `"al"` and
`"telemetry"` choose a mechanism. Simulators do not clamp torque by default, and actuator
limits on hardware remain the caller's.

`step(x, reference, budget_s=...)` starts another SQP iteration only while the time spent
plus that iteration's predicted cost fits the budget. At least one iteration runs and the
cut is at an iteration boundary, so the budget holds to within one iteration. It is not a
hard deadline: at a budget of 60% of the unbudgeted median, more than half the calls still
ran over. `iterations`, `budget_hit` and `wall_s` report what happened.

## Floating base

The state is `[p; quaternion xyzw; q_joints; v]` and each knot's tangent is
`[v_lin; omega; dq_joints; dv]`. The dynamics defect at a knot is GRiD's state difference
between the stepped state and its successor, with the logarithm on the base, and the row is
normalized by the successor's difference Jacobian. `BSQP.get_lambda()` returns the
multipliers in these row coordinates, shape (B, N + 2, 2 nv).

On a contact-force module `BSQP.contact_frames` lists the baked frames and
`fc_slots(frame, "n"|"f")` gives a frame's six wrench slots or one half. The wrenches are
world-aligned about the frame origin. They are the model's account of contact, not commands.

## C++/CUDA interface

`BSQP<T>` in `gato/bsqp/bsqp.cuh` is the header-only solver that the Python class wraps. It
takes the constructor arguments of `SolverParams` and the same `enable_limit_*`, `add_*` and
`set_*` calls on host pointers, and `solve(d_xu, ProblemInputs)` on device pointers you own:
`d_x_s_batch` (B, nx), `d_reference_traj_batch` (B, 6N) and the plan in the Python layout,
warm start in and solution out. Plant, horizon and variant are compile-time (`KNOT_POINTS`,
`GATO_PLANT_NAME`, `GATO_PLANT_HEADER`). `python -m gato.paths --robot R --N N` prints the
include directories, defines and flags.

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

- `IdentifiedWrenchSampler` and `CEMForceEstimator`
- Go2 gait scheduling (`GaitSchedule`, `GaitProgrammer`)
- `gato.linsys_autotune`, `gato.certificate` and `ArmTrackEnv`

To report a discrepancy, open an issue with the URDF, the module name
(`gato.module_name(plant, N, variant)`), the `SolverParams` and a replayable `.npz` of the
state, reference and warm start.
