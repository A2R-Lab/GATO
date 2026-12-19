# GATO documentation

GATO solves batches of trajectory optimization problems on the GPU and runs model predictive
control on robot arms and floating-base robots. Start with the [quick start](readme.md), then
run the [examples](examples.md).

[Project page](https://a2r-lab.org/GATO/) · [Source](https://github.com/A2R-Lab/GATO) · [PyPI](https://pypi.org/project/gato-mpc/)

| | |
|---|---|
| [Quick start](readme.md) | Install, one solve, one control step |
| [Examples](examples.md) | Numbered demos from one solve to a simulator in the loop |
| [Robots](robots.md) | Shipped robots, your own URDF, module variants, the floating base |
| [Constraints](constraints.md) | Joint limits, cones, collision and Cartesian rows |
| [Cost menu](cost_menu.md) | Objectives beyond quadratic tracking |
| [API reference](api.md) | The solver, controller, simulators and builder, from the docstrings |
| [Conventions](consumer_contract.md) | What an integration depends on, and what is stable |
| [Feature status](status.md) | What is tested, what is experimental, operating limits |
| [Development](development.md) | Build, tests, the signed receipt, releasing |

```{toctree}
:maxdepth: 1
:hidden:
:caption: Use

Quick start <readme>
Examples <examples>
robots
constraints
Cost menu <cost_menu>
api
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: Integrate

consumer_contract
Feature status <status>
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: Develop

development
Dynamics layer <dynamics>
receipt
changelog
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: Paper

Paper figures <paper_figures>
```
