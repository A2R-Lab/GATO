# Feature status and limits

GATO is research software, not a certified robot controller. "Tested" below means committed
tests exercise the capability on the listed robots. It is not a guarantee for every problem,
robot or combination of features.

| Capability | Tested on | Limit |
|---|---|---|
| Batched fixed-base solves, PCG and direct linear solvers, warm starts | Indy7 and iiwa14 at 8, 16, 32, 46, 64 and 128 knots; FR3, Gen3 and UR5e at 64 | Other horizons and tunings need their own validation |
| Controller, policy, and PyTorch and JAX device arrays | Closed loops gated bit-identical between host and device paths | A hypothesis batch scores on the host |
| URDF code generation and local builds | Every shipped robot and a custom-robot build | NVIDIA CUDA only. Wheels carry no compiled modules |
| Limit boxes, tool rows, linear and conic control rows, collision and contact-position rows | Derivative, residual and mechanism tests; a closed-loop velocity box on a simulated arm | A finite-budget solve need not be feasible. Enforcement needs a horizon that can brake: 32 knots at 10 ms on the tested figure-8 |
| `fc`, `eh` and `rk4` variants | 16-knot modules: `fc` on the Indy7, iiwa14 and Go2, `eh` on the Indy7 and iiwa14, `rk4` on the iiwa14 and Go2 | Variants do not combine. The exact Hessian helps some tasks only |
| Go2 floating base, standing with contact forces, centre-of-mass term | 16-knot modules, MuJoCo standing | Standing only. Longer horizons are untested |
| Gait schedule, foot masks and swing targets | Solver-level foot lift | The schedule is given, not discovered. Closed-loop weight shift and foot lift are in development |

## Variants and features

A feature a module does not carry is refused with an error naming it.

| Feature | default | `fc` | `eh` | `rk4` |
|---|---|---|---|---|
| Floating base | yes | yes | no | yes |
| Cost menu | yes | yes | yes | yes |
| Gravity target of the cost menu | fixed base | fixed base | fixed base | fixed base |
| Second cost frame | robots built with `cost_frames` | same | same | same |
| Centre-of-mass term | robots built with `com=True` | same | same | same |
| Contact-force slots | no | yes | no | no |
| Contact-position rows | robots with contact frames | same | same | same |
| Collision rows | yes | yes | yes | yes |
| Exact Hessian and cost curvature | no | no | yes | no |

## Operating limits

- Joint limits are reduced, not guaranteed. The controller installs ADMM limit rows on
  fixed-base arms, and a raw `BSQP` installs none. A plan can still violate a bound, and the
  simulated motion can exceed the plan. Read `StepResult.row_viol`, and keep a torque clamp
  and a safety layer on hardware. See [constraints](constraints.md).
- Contact wrenches of the `fc` variant describe the model's contact forces. Apply
  `StepResult.u` or `SolveResult.u0()` only.
- On a floating base with the default single-precision fast-math build, one integration step
  can misplace the base when the base rotates by a small nonzero angle in that step. On the
  Go2 at 0.55 m/s and a 10 ms step, the position error was up to 90% of the translation of
  the step for rotations between 2e-8 and 2e-7 rad, 5 to 6% between 1e-6 and 3e-6 rad, about
  1% near 1e-5 rad and 0.05% at 1e-4 rad. The error depends on the rotation axis and the
  angle, and these values are observations on one sweep, not bounds. In the 300-tick
  standing test, none of the 4,500 planned intervals rotated by less than 1e-6 rad and 21
  rotated by between 1e-6 and 1e-5 rad. The cause is the fast-math sine in the small-angle
  formulas. Fixed-base arms do not use this integration step.
- Internal solve time and `MPCController.step` wall time have different boundaries, and
  neither covers a whole robot cycle. A time budget is checked at iteration boundaries. It
  is not a real-time guarantee.
- One solver instance runs one solve at a time, on the default CUDA stream.
- The published figures describe the paper's experiments, not the latest code. See the
  [figure protocols](../examples/paper-figures/README.md).
- MuJoCo is pinned below 3.14. Release 3.14.0 crashed compiling the Go2 URDF, and later
  releases are untested.

## Known issue in 0.2.3

With ADMM limits, `exact_hessian` or `cost_curvature` on, and `admm_linsys="bdsv_factor"`, the
direct factorization can fail for a batch member. The solver then skips the linear solve but
still updates that member's ADMM variables, so later iterations and warm-started solves can
start from a wrong constraint state. The only sign is a count of 2 in `stats.pcg_iters`. Both
options are off by default, and we have not seen the failure without them. `MPCController`
selects `bdsv_factor` by default from 64 knots.

To avoid it, turn the second-order option off or set `admm_linsys="pcg"`. PCG reached a higher
cost in the same ten iterations on our Indy7 and iiwa14 checks. The 0.3.0 development version
fixes the issue.

## What the receipt proves

`gpu-proof.json` is a signed record that the full test suite passed on a GPU at the commit
it names, on the modules in [`test/receipt_modules.txt`](../test/receipt_modules.txt), with
no test skipped. It covers bitwise reference solves, determinism, derivative checks and
specific simulated scenarios. It is correctness evidence for those tests. It says nothing
about runtime, about robots and settings outside them, or about hardware.
