# Robots

## Shipped robots

| Robot | Kind | Notes |
|---|---|---|
| `indy7`, `iiwa14` | Fixed-base arms | Tested at 8, 16, 32, 46, 64 and 128 knots |
| `fr3`, `gen3`, `ur5e` | Fixed-base arms | Tested at 64 knots |
| `go2` | Floating-base quadruped | Tested at 16 knots. Longer floating-base horizons are heavy to compile |

A module for any other horizon is built on demand, within what the machine can compile.
`gato.robot_urdf(name)` returns the bundled URDF, `gato.robot_info(name)` its metadata and
`gato.available()` the compiled modules.

## Your own URDF

```python
gato.register_robot("myarm", "myarm.urdf", N=[32, 64], ee_frame="EE")
solver = gato.BSQP("myarm.urdf", batch_size=8, N=32, dt=0.01, plant_type="myarm")
```

`register_robot` generates the dynamics into the per-host cache in seconds, and the first
solver for each horizon compiles its module there. In a checkout, `gato.build(...)` takes
the same robot options and compiles into `python/gato/`. GATO handles serial chains, and
rotated inertial origins in the URDF are accepted as they are.

| Option | Meaning |
|---|---|
| `ee_frame` | The tool frame: a fixed joint of the URDF, by its original name |
| `floating_base=True` | A free-flyer root with a quaternion |
| `planar_base=True` | A holonomic planar base `[px, py, theta]` ahead of the joints. `gato.pinocchio_model` builds the matching Pinocchio model |
| `contact_frames=[...]` | Joints baked as contact frames, for contact rows and contact forces |
| `joint_dynamics=True` | Bakes the URDF's joint damping and friction, the friction as a smooth `tanh` of width `friction_width` |
| `joint_armature=` | Reflected rotor inertia: a scalar for every joint, or a vector of length nv in velocity order, in kg m² on a revolute joint and kg on a prismatic one |
| `cost_frames=[...]` | Extra frames for the [cost menu](cost_menu.md) |
| `com=True` | Bakes the centre-of-mass term |

A simulator that models rotor inertia needs the same armature on its side.
`gato.envs.ArmTrackEnv` builds its own model, so set `env.model.armature` there
([example 21](../examples/21_rotor_armature.py)).

## Module variants

A module is compiled per robot, horizon and variant. The batch size is a runtime argument.

| Variant | Adds | Request |
|---|---|---|
| default | | |
| `fc` | One contact wrench per contact frame appended to the control | `gato.build(..., contact_forces=True)` |
| `eh` | The exact Hessian | `gato.build(..., exact_hessian=True)` |
| `rk4` | The fourth-order Runge-Kutta step | `gato.build(..., integrator="rk4")` |

`register_robot(..., variant="fc")` requests the same from a wheel. Load one with
`gato.BSQP(..., variant="fc")`. The tested variant modules are at 16 knots: `fc` on the
Indy7, iiwa14 and Go2, `eh` on the Indy7 and iiwa14, and `rk4` on the iiwa14 and Go2. Variants do not combine, and the
[status page](status.md#variants-and-features) lists what each carries.

## Floating base

The Go2 state is `[p; quaternion xyzw; q_joints; v]`. `gato.common.state_difference` and
`check_floating_state` are the manifold helpers and `gato.worlds.MuJoCoWorld(floating=True)`
the ground-plane simulator.

The `fc` variant appends a world-aligned wrench `[n; f]` per foot to the control. The
wrenches are the solver's account of contact, not commands to the robot. A standing loop
with a force reference of a quarter of the weight per foot and the moment slots pinned
holds the stance height in MuJoCo. Seed the stance from forward kinematics with the feet on
the ground, because the shipped keyframe starts them about 8.5 cm above it. An asymmetric
force reference does not by itself shift weight.

```sh
python examples/07_go2_floating.py --fc
```

`add_contact_pos_rows` holds or moves the feet, and `gato.gait.GaitSchedule` with
`GaitProgrammer` writes a given gait into the solver each tick. Standing is tested.
Weight shift, foot lift and walking are in development.
