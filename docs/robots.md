# Robots

## Shipped robots

| Robot | Kind | Notes |
|---|---|---|
| `indy7`, `iiwa14`, `fr3`, `gen3`, `ur5e` | Fixed-base arms | Any horizon |
| `go2` | Floating-base quadruped | 16 knots only |

`gato.robot_urdf(name)` returns the bundled URDF, `gato.robot_info(name)` its metadata and
`gato.available()` the compiled modules.

## Your own URDF

```python
gato.register_robot("myarm", "myarm.urdf", N=[32, 64], ee_frame="EE")
solver = gato.BSQP("myarm.urdf", batch_size=8, N=32, dt=0.01, plant_type="myarm")
```

`register_robot` generates the dynamics into the per-host cache in seconds, and the first
solver for each horizon compiles its module there. In a checkout, `gato.build(...)` takes
the same robot options and compiles into `python/gato/`. GATO handles serial chains.

| Option | Meaning |
|---|---|
| `ee_frame` | The tool frame: a fixed joint of the URDF, by its original name |
| `floating_base=True` | A free-flyer root with a quaternion |
| `planar_base=True` | A holonomic planar base `[px, py, theta]` ahead of the joints. `gato.pinocchio_model` builds the matching Pinocchio model |
| `contact_frames=[...]` | Joints baked as contact frames, for contact rows and contact forces |
| `joint_dynamics=True` | Bakes the URDF's joint damping and friction, the friction as a smooth `tanh` of width `friction_width` |
| `joint_armature=` | Reflected rotor inertia per joint, a scalar or a vector, in kg m² |
| `cost_frames=[...]` | Extra frames for the [cost menu](cost_menu.md) |
| `com=True` | Bakes the centre-of-mass term |

## Module variants

A module is compiled per robot, horizon and variant. The batch size is a runtime argument.

| Variant | Adds | Request |
|---|---|---|
| default | | |
| `fc` | One contact wrench per contact frame appended to the control | `gato.build(..., contact_forces=True)` |
| `eh` | The exact Hessian | `gato.build(..., exact_hessian=True)` |
| `rk4` | The fourth-order Runge-Kutta step | `gato.build(..., integrator="rk4")` |

`register_robot(..., variant="fc")` requests the same from a wheel. Load one with
`gato.BSQP(..., variant="fc")`. Variants do not combine, and the
[status page](status.md#variants-and-features) lists what each carries.

## Floating base

The Go2 state is `[p; quaternion xyzw; q_joints; v]`. `gato.common.state_difference` and
`check_floating_state` are the manifold helpers and `gato.worlds.MuJoCoWorld(floating=True)`
the ground-plane simulator.

The `fc` variant appends a world-aligned wrench `[n; f]` per foot to the control. The
wrenches are the solver's account of contact, not commands to the robot. A standing loop
with a force reference of a quarter of the weight per foot and the moment slots pinned
holds the stance height in MuJoCo:

```sh
python examples/07_go2_floating.py --fc
```

`add_contact_pos_rows` holds or moves the feet, and `gato.gait.GaitSchedule` with
`GaitProgrammer` writes a given gait into the solver each tick. Standing is tested.
Weight shift, foot lift and walking are in development.
