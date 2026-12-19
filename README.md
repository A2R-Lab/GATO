# GATO
> GPU-Accelerated Trajectory Optimization

GATO solves batches of trajectory optimization problems on the GPU and runs model predictive
control on robot arms and floating-base robots. It is the solver from
["GATO: GPU-Accelerated and Batched Trajectory Optimization for Scalable Edge Model Predictive Control"](https://arxiv.org/abs/2510.07625).
[GRiD](https://github.com/A2R-Lab/GRiD) generates the dynamics of each robot from its URDF and
[GLASS](https://github.com/A2R-Lab/GLASS) provides the linear algebra.

[Documentation](https://a2r-lab.org/GATO/docs/) · [Examples](examples/README.md) ·
[Feature status](docs/status.md) · [Paper reproduction](examples/paper-figures/README.md) ·
[Changelog](CHANGELOG.md)

## Install

GATO needs Linux, an NVIDIA GPU, a CUDA toolkit that supports it (12 or newer, 12.8 for an
RTX 50-series card) with `nvcc` on `PATH`, a C++17 compiler (gcc 11 or newer) and Python 3.10
or newer with its development headers (`build-essential python3-dev python3-venv` on Ubuntu).
It is developed on Ubuntu 22.04 and 24.04.

```sh
pip install gato-mpc        # the import name is gato
```

The wheel carries no compiled solver. The first solver constructed for a robot and horizon
compiles its CUDA module into `~/.cache/gato`, which takes a few minutes once and 1 to 7 GB of
RAM depending on the robot. Construct the solver before a control loop starts, so the compile
does not land inside it.

## Solve

```python
import numpy as np, gato

solver = gato.BSQP(gato.robot_urdf("indy7"), batch_size=8, N=32, dt=0.01, plant_type="indy7")
x0 = np.zeros((8, solver.nx), dtype=np.float32)      # [q, qd] per batch entry
goals = np.zeros((8, 32 * 6), dtype=np.float32)      # (x, y, z, 0, 0, 0) per knot
goals[:, 0::6], goals[:, 2::6] = 0.35, 0.5
res = solver.solve(x0, goals)                        # cold start: hold at x0
res = solver.solve(x0, goals, xu_warm=res.xu)        # warm start from the last plan
print(res.u0(0), res.stats.sqp_iters, res.solve_time_us)
```

The eight problems solve at once. The target is the tool position in metres in the world
frame, which is the URDF root on a fixed base, and the three trailing slots per knot are
reserved. `plant_type` names the robot whose module is loaded, and the URDF must be the one
that module was generated from. `res.u0(0)` is the first control of batch entry 0.

A solve runs one SQP iteration by default, the real-time setting, so the printed plan is not
a converged trajectory. Pass `max_sqp_iters=10` to `BSQP` to iterate further.

Inputs may be NumPy, PyTorch or JAX arrays and the result comes back as the same kind. CUDA
tensors stay on the device.

## Control

```python
arm = gato.BSQP(gato.robot_urdf("indy7"), batch_size=1, N=32, dt=0.01, plant_type="indy7")
controller = gato.MPCController(arm)     # owns the warm start and the joint-limit rows
x, reference = x0[0], goals[0]           # the measured [q, qd] and the tool target per knot, 6 N values
controller.reset(x)
step = controller.step(x, reference)
u = step.u                               # the torque to apply
```

Call `step` once per `dt` with the newly measured state and the reference window advanced by
one knot. The controller warm-starts each solve from its previous plan shifted by one knot.

## Where to go next

The examples are in the repository, not in the wheel, and several need Pinocchio, MuJoCo or
gymnasium. Clone the repository and install as in [From a checkout](#from-a-checkout) to run
them.

| To | Read | Run |
|---|---|---|
| Solve a batch with different parameters per entry | [Conventions](docs/consumer_contract.md#solve-interface) | [02](examples/02_batched_solve.py) |
| Close the loop on a simulator | [Conventions](docs/consumer_contract.md) | [03](examples/03_mpc_loop.py), [14](examples/14_mujoco_closed_loop.py) |
| Enforce joint limits, cones, collision or Cartesian rows | [Constraints](docs/constraints.md) | [06](examples/06_constraints.py), [09](examples/09_mpc_with_limits.py), [12](examples/12_constraint_mechanisms.py) |
| Shape the objective | [Cost menu](docs/cost_menu.md) | [16](examples/16_cost_menu.py) to [18](examples/18_robust_reference.py) |
| Use your own URDF, a floating base or a module variant | [Robots](docs/robots.md) | [05](examples/05_build_your_robot.py), [07](examples/07_go2_floating.py) |
| Pass PyTorch or JAX tensors | [Conventions](docs/consumer_contract.md#solve-interface) | [10](examples/10_torch_jax_arrays.py) |
| Call the solver from C++/CUDA | [Conventions](docs/consumer_contract.md#ccuda-interface) | [examples/cpp](examples/cpp/) |
| Know what is tested and what is experimental | [Feature status](docs/status.md) | |

## From a checkout

```sh
git clone https://github.com/A2R-Lab/GATO.git && cd GATO
./tools/install.sh --test                  # project .venv, with Pinocchio and MuJoCo for the examples
MODULES="indy7:64" JOBS=2 ./tools/build.sh
source .venv/bin/activate
python examples/01_single_solve.py
```

Build options, the test tiers and the signed GPU receipt are in
[Development](docs/development.md).

## The paper

`examples/paper-figures/` holds one script per reproducible figure (3, 4, 5 and 7). The published figures describe the
paper's experiments, not the latest code. See the
[figure protocols](examples/paper-figures/README.md).

```bibtex
@inproceedings{du2026gato,
    title={GATO: GPU-Accelerated and Batched Trajectory Optimization for Scalable Edge Model Predictive Control},
    author={Alexander Du and Emre Adabag and Gabriel Bravo and Brian Plancher},
    booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
    year={2026},
    month={June}
}
```

## Funding acknowledgement

This material is based upon work supported by the National Science Foundation
(under Awards [2411369](https://www.nsf.gov/awardsearch/show-award/?AWD_ID=2411369)
and [2246022](https://www.nsf.gov/awardsearch/show-award?AWD_ID=2246022)). Any opinions,
findings, conclusions, or recommendations expressed in this material are those
of the authors and do not necessarily reflect those of the funding organizations.
