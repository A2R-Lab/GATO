# The cost menu

A `CostMenu` replaces the tracking objective with up to eight terms, each a residual under
an activation. It is runtime data: build it in Python, apply it with
`BSQP.set_cost_menu(menu)`, and remove it with `clear_cost_menu()`. `solve` keeps its
reference argument, and the menu does not read it.

For a target that moves every control step, call
`BSQP.update_cost_menu(frame_pos=..., orientation=...)`. It uploads the named targets only
and costs microseconds. Weights, bounds and activations change by applying the menu again.

## Terms

| Term | Residual | Size |
|---|---|---|
| `frame_pos` | Tool position minus target | 3 |
| `orientation` | Rotation error of the tool as a rotation vector. The target is a rotation matrix | 3 |
| `velocity` | Tool twist minus target, linear then angular, world axes | 6 |
| `frame_pos_2` | Position of a second frame minus target | 3 |
| `state` | `[q; qd]` minus target | nx |
| `input` | Actuated torques minus target | actuated width |
| `linear_x` | `A x + b` minus target | nx |
| `linear_u` | `A u + b` minus target | actuated width |

A term is a `Term(weight, target, activation, eps, lower, upper)`, and the two linear
features are `LinearTerm`s with `A` and `b`. Weights are per entry and nonnegative. The
target of `input` may be `"gravity"` with `CostMenu.q_ref`, so that holding the arm against
gravity is not priced as effort. `input` and `linear_u` act on the actuated torques only,
also on a contact-force module whose control includes wrench slots.

Every value is per knot. Give it with the term's size to use it at every knot, with shape
(N, size) to vary it over the horizon, or (B, N, size) to vary it per batch entry.
Activation names and `eps` are shared across the batch.

## Activations

| Activation | Value | Parameter |
|---|---|---|
| `quadratic` | `w r² / 2` | |
| `pseudo_huber` | Quadratic below `eps`, linear above | `eps` |
| `relaxed_log_barrier` | Log barrier inside `[lower, upper]` with a quadratic extension | `eps`, the relaxation distance |
| `quadratic_barrier` | Quadratic penalty outside `[lower, upper]` | |
| `smooth_hinge` | Flat inside the bounds, quadratic just past one, linear further out | `eps` |
| `none` | The term is off at that knot | |

The three barrier kinds act on the feature value and need `lower` and `upper`. `frame_pos`
and `orientation` take no bounds. Every term uses a Gauss-Newton Hessian, so the stage
Hessian stays positive semidefinite under every activation.

## What stays

The joint-limit barriers of the tracking objective and the
[constraint row groups](constraints.md) stay in force under a menu. The setters of the
tracking objective (`set_cost_weights`, `set_q_pos_cost`, `set_q_nom`, `set_u_cost_vec`)
raise while a menu is on, so a weight cannot be counted twice or ignored. A menu with
quadratic activations matches the tracking objective to rounding, not bitwise.

## Cost frames

The tool is cost frame 0. Extra frames are baked with the robot:
`gato.register_robot(..., cost_frames=["A4"])`. They become frames 1, 2 and so on, and
`frame_pos_2` addresses frame 1. The shipped arms carry frame 0 only. The Go2 carries its
imu and four feet.

## Floating base

Fixed-base robots and free-flyer robots with single-axis joints carry the menu
(`BSQP.cost_menu_available`). On a floating base the widths differ from the table above:

| Quantity | Width | On the Go2 |
|---|---|---|
| `state` target, a stored state with the base pose as position and quaternion | nq + nv | 37 |
| `state` weights and bounds, in the tangent: base position, base orientation, joints, velocities | 2 nv | 36 |
| `linear_x`, acting on `[q_joints; qd]` | 2 nv - 6 | 30 |
| `input` and `linear_u`, the actuated torques | nv - 6 | 12 |

The base rows of `state` take no bound, and the gravity target is refused. Cost frame 0 is
the imu on the Go2, so `frame_pos`, `orientation` and `velocity` act on the base.

## The centre-of-mass term

`BSQP.set_com_cost(target, weight)` adds a quadratic on the centre of mass to whichever
objective is on. The target is (3,), (N, 3) or (B, N, 3). It needs a robot built with
`com=True`, which the Go2 is. `com_position(q)` evaluates the same point and
`clear_com_cost()` removes the term. It is a cost on position, not a balance condition.

## Reading the cost

`BSQP.cost_menu_terms(xu)` returns the value of every term along a trajectory, shape
(B, N, 8) in `gato.cost_menu.TERMS` order.

Examples 16 to 19 walk through the menu: the tracking objective as a menu, a tool pose with
a held elbow and a gravity-relative effort cost, a robust activation against outliers, and
a standing reference for the Go2.
