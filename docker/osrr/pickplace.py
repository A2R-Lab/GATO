"""Pick-and-place with an unmodelled 15 kg pendulum (Fig. 7, Table I).

--code current   the present solver (package gato) with the two presets of
                 reproduce_fig7_pickplace.py: "stop" and "pass-through"
--code paper     the authors' ICRA-26 branch (package bsqp), run from /paper, with the
                 paper's protocol

Both use the scenario list of reproduce_fig7_pickplace.py (seed 0), so scenario k is the
same payload everywhere. One JSON line per episode is appended to $OUT_DIR, and a rerun
skips the episodes that are already there; long pools can be collected in short pieces.

The paper branch advances the simulation by the measured wall time of every solve, which
makes the result depend on the machine and its load. --pace replaces its clock by one that
counts every solve as a fixed number of milliseconds; --pace wall keeps the original.
"""
import argparse
import contextlib
import io
import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("OUT_DIR", "/out"))
FIGS = "/workspace/examples/paper-figures"
REFRESH = {"stop": {1: 15, 8: 100, 32: 99, 128: 98}, "pass-through": {1: 26, 8: 83, 32: 97, 128: 95}}
PAPER = {1: 33.0, 4: 78.2, 8: 91.8, 16: 95.0, 32: 96.4, 64: 97.6, 128: 99.2}
PRESETS = {"stop": dict(estimator="fe", goal_ramp=1.5, settle_time=0.1),
           "pass-through": dict(estimator="wid", goal_ramp=0.0, settle_time=0.0)}


class FixedClock:
    """Stands in for the time module: each solve appears to take `seconds`."""

    def __init__(self, seconds):
        self.now, self.seconds = 0.0, seconds

    def time(self):
        self.now += self.seconds
        return self.now


def scenario_list(count, seed=0):
    """The scenarios of reproduce_fig7_pickplace.py, in its order."""
    state = np.random.RandomState(seed)
    result = []
    for _ in range(count):
        length, damping = state.uniform(0.3, 0.7), state.uniform(0.1, 0.6)
        magnitude, axis = state.uniform(0.0, 0.6), state.normal(size=3)
        result.append({"mass": 15.0, "length": length, "damping": damping,
                       "initial_angle": axis / (np.linalg.norm(axis) + 1e-12) * magnitude})
    return result


def current_runner(task):
    sys.path.insert(0, FIGS)
    import _pickplace_runner as runner_module
    runner = runner_module.ExperimentRunner("iiwa14")
    preset = PRESETS[task]
    defaults = {**runner_module.PICKPLACE_MPC_DEFAULTS,
                "goal_ramp": preset["goal_ramp"], "settle_time": preset["settle_time"]}

    def episode(batch, pendulum, _index):
        result = runner.run_pickplace_sweep(
            batch_sizes=[batch], N=16, dt=0.01, sim_dt=0.001, plant_type="iiwa14",
            pendulum_config=pendulum, mpc_defaults=defaults, start_config="ready",
            verbose=False, estimator=preset["estimator"])[batch]
        if not result["success"]:
            raise RuntimeError(result["error"])
        sequence = result["per_sequence"][0]
        return sequence["goal_outcomes"], sequence["time_to_all_reached"], result["avg_solve_time_ms"]
    return episode


def paper_runner(pace):
    sys.path[:0] = ["/paper/python", "/paper/examples"]
    import pinocchio as pin
    from bsqp import config, mpc_controller
    if mpc_controller.ForceEstimator is None:
        raise RuntimeError("force_estimator was not found: run from /paper")
    if pace != "wall":
        mpc_controller.time = FixedClock(float(pace) / 1000.0)
    urdf = "/paper/examples/iiwa_description/iiwa14.urdf"
    model = pin.buildModelFromUrdf(urdf)
    start = np.hstack((config.IIWA14_START_CONFIGS["zero"], np.zeros(7)))

    def episode(batch, pendulum, index):
        np.random.seed(index)   # the force estimator draws its rotations from the global generator
        mpc = mpc_controller.MPC_GATO(
            model=model, model_path=urdf, N=16, dt=0.01, batch_size=batch, plant_type="iiwa14",
            pendulum_config=pendulum, track_full_stats=False,
            solver_params=config.PICKPLACE_SOLVER_PARAMS)
        _, stats = mpc.run_mpc_goals(start, config.PICKPLACE_DEFAULT_GOALS, sim_dt=0.001, goal_timeout=5.0)
        return stats["goal_outcomes"], stats["time_to_all_reached"], float(np.mean(stats["solve_times"]))
    return episode


def read_pool(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(name, rows, reference):
    """Print the pool and return {batch: (episode rate, target rate)} in percent."""
    rates = {}
    print(f"\n{name}")
    print(f"{'M':>4} {'episodes':>9} {'all 5 targets [%]':>18} {'per target [%]':>15} {'mean time [s]':>14} {reference[0]:>24}")
    for batch in sorted({r["batch"] for r in rows}):
        mine = [r for r in rows if r["batch"] == batch]
        reached = [o == "reached" for r in mine for o in r["outcomes"]]
        times = [r["time"] for r in mine if r["time"] is not None]
        full, target = 100.0 * len(times) / len(mine), 100.0 * float(np.mean(reached))
        rates[batch] = (full, target)
        mean_time = f"{np.mean(times):14.1f}" if times else f"{'-':>14}"
        print(f"{batch:4d} {len(mine):9d} {full:18.1f} {target:15.1f} {mean_time} {reference[1].get(batch, float('nan')):24.1f}")
    return rates


def pool_path(code, task, pace):
    return OUT / (f"pickplace_current_{task}.jsonl" if code == "current" else f"pickplace_paper_{pace}ms.jsonl")


def collect(code, task, pace, batches, first, last, shard=(0, 1)):
    """Run the scenarios first..last (one-based) that are not in the pool; return its rows.

    shard = (k, n) takes every n-th scenario, so that n processes can share one pool."""
    path = pool_path(code, task, pace)
    rows = read_pool(path)
    done = {(r["scenario"], r["batch"]) for r in rows}
    wanted = [(s, b) for s in range(first, last + 1) for b in batches
              if (s, b) not in done and s % shard[1] == shard[0]]
    if wanted:
        episode = current_runner(task) if code == "current" else paper_runner(pace)
        scenarios = scenario_list(last)
        for scenario, batch in wanted:
            with contextlib.redirect_stdout(io.StringIO()):
                outcomes, time_all, solve_ms = episode(batch, scenarios[scenario - 1], scenario)
            row = dict(scenario=scenario, batch=batch, outcomes=outcomes, time=time_all, solve_ms=solve_ms)
            rows.append(row)
            with open(path, "a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(f"scenario {scenario:3d}  M={batch:<4d} {sum(o == 'reached' for o in outcomes)}/5 targets", flush=True)
    return rows


def fisher(k, n, k_ref, n_ref=100):
    """Two-sided p-value of Fisher's exact test for k of n against k_ref of n_ref."""
    total = k + k_ref
    weights = [comb(n, i) * comb(n_ref, total - i) if 0 <= total - i <= n_ref else 0 for i in range(n + 1)]
    return sum(w for w in weights if w <= weights[k]) / sum(weights)


def check_current(rates, task, rows):
    """C1 and C2. Below 30 episodes a band of 15 points is narrower than chance, so a test replaces it."""
    single = rates[1][0]
    many = [m for m in rates if m > 1]
    episodes = {m: sum(r["batch"] == m for r in rows) for m in rates}
    if min(episodes.values()) >= 30:
        agreement = (f"C2 {task}: every cell within 15 points of the authors' refresh",
                     all(abs(rates[m][0] - REFRESH[task][m]) <= 15 for m in rates))
    else:
        p = {m: fisher(round(rates[m][0] * n / 100), n, REFRESH[task][m]) for m, n in episodes.items()}
        agreement = (f"C2 {task}: every cell compatible with the authors' refresh (Fisher's exact test, "
                     f"smallest p = {min(p.values()):.2f}, at least 0.01 needed)", min(p.values()) >= 0.01)
    return [
        (f"C1 {task}: every batch at least 30 points above the single solve",
         all(rates[m][0] >= single + 30 for m in many)),
        agreement,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", choices=("current", "paper"), required=True)
    parser.add_argument("--task", choices=tuple(PRESETS), default="stop")
    parser.add_argument("--pace", default="10", help="paper code: milliseconds per solve, or 'wall'")
    parser.add_argument("--batches", default="1,8,32,128")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=10)
    parser.add_argument("--shard", default="0/1", help="k/n: only every n-th scenario, for n parallel processes")
    parser.add_argument("--summary", action="store_true", help="only print the pool that is already there")
    args = parser.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    if args.summary:
        rows = read_pool(pool_path(args.code, args.task, args.pace))
    else:
        rows = collect(args.code, args.task, args.pace, batches, args.first, args.last,
                       tuple(int(v) for v in args.shard.split("/")))
    if args.code == "current":
        rates = summarize(f"Fig. 7, current code, task {args.task}", rows,
                          ("refresh, all 5 [%]", REFRESH[args.task]))
        checks = check_current(rates, args.task, rows) if set(rates) == set(REFRESH[args.task]) else []
    else:
        rates = summarize(f"Table I, paper branch, {args.pace} ms per solve", rows, ("Table I, per target [%]", PAPER))
        checks = [("C3 per target: M=1 at most 50 %, M=8 at least 75 %, M=32 and M=128 at least 90 %",
                   rates[1][1] <= 50 and rates[8][1] >= 75 and rates[32][1] >= 90 and rates[128][1] >= 90)
                  ] if {1, 8, 32, 128} <= set(rates) else []
    for label, ok in checks:
        print(f"[check] {'PASS' if ok else 'FAIL'}  {label}")


if __name__ == "__main__":
    main()
