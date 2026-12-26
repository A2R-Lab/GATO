"""Fig. 4 and Fig. 5 with the repository's own scripts, checked against the paper.

Both use fixed pacing or no simulation at all, so the numbers do not depend on how
fast or how busy the GPU is.
"""
import argparse
import importlib
import itertools
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FIGS = Path("/workspace/examples/paper-figures")
OUT = Path(os.environ.get("OUT_DIR", "/out"))
# Read from the curves of Fig. 4 in the paper at SQP iteration 100.
PAPER_FIG4_END = {"1 (ρ=1e-1)": 0.375, "2": 0.285, "4": 0.26, "8": 0.225,
                  "16": 0.205, "32": 0.19, "64": 0.18, "128": 0.17}


def run_script(name, *args):
    subprocess.run([sys.executable, str(FIGS / name), *args], check=True, cwd="/workspace")


def load(name):
    """Load a file that run_script has just written."""
    source = FIGS / "data" / name
    shutil.copy(source, OUT / name)
    with open(source, "rb") as stream:
        return pickle.load(stream)


def report(checks):
    for label, ok in checks:
        print(f"[check] {'PASS' if ok else 'FAIL'}  {label}")
    return all(ok for _, ok in checks)


class PaperSolver:
    """The solver of the paper branch behind the call that reproduce_fig4_hparam.py makes."""

    def __init__(self, urdf, batch, q_cost, qd_cost, u_cost, n_cost, iterations, rho_batch=None, rho=1e-3):
        interface = importlib.import_module("bsqp.interface")
        # the settings of examples/gato_hparam_batch.ipynb
        self.solver = interface.BSQP(
            model_path=urdf, batch_size=batch, N=64, dt=0.05, max_sqp_iters=iterations, kkt_tol=0.0,
            max_pcg_iters=200, pcg_tol=1e-3, solve_ratio=1.0, mu=1.0, q_cost=q_cost, qd_cost=qd_cost,
            u_cost=u_cost, N_cost=n_cost, q_lim_cost=0.0, vel_lim_cost=0.0, ctrl_lim_cost=0.0,
            rho=rho, rho_batch=rho_batch, adapt_rho=True, plant_type="iiwa14")
        self.nx, self.nu = self.solver.nx, self.solver.nu

    def solve(self, x0, reference):
        self.solver.solve(x0, reference, np.zeros_like(self.solver.XU_B))
        stats = self.solver.get_stats()
        return SimpleNamespace(stats=SimpleNamespace(
            initial_merit=stats["initial_merit"], min_merit=stats["min_merit"]))


def fig4(goals, batches="2,8,32,64,128", shard=(0, 1), code="current", compare_with_paper=True):
    """The 24 cost settings of reproduce_fig4_hparam.py, one result file each, so that a long
    run can be split. Goals are drawn with the index of the setting as the seed."""
    sys.path.insert(0, str(FIGS))
    script = importlib.import_module("reproduce_fig4_hparam")
    if not hasattr(script, "current_solver"):
        script.current_solver = script.build_solver
    script.build_solver = PaperSolver if code == "paper" else script.current_solver
    if code == "paper":
        sys.path.insert(0, "/paper/python")
        urdf = "/paper/examples/iiwa_description/iiwa14.urdf"
    else:
        urdf = script.C.resolve_model("iiwa14")[0]
    sizes = [int(b) for b in batches.split(",")]
    grid = list(itertools.product(script.Q_LIST, script.QD_LIST, script.U_LIST, script.N_LIST))
    files = [OUT / f"fig4_{code}_{goals}goals_cost{i:02d}.json" for i in range(len(grid))]
    for i, (costs, path) in enumerate(zip(grid, files)):
        if i % shard[1] != shard[0] or path.exists():
            continue
        np.random.seed(i)
        curves = script.run_config(urdf, costs, sizes, goals, 100)
        path.write_text(json.dumps({k: v.tolist() for k, v in curves.items()}))
        print(f"cost setting {i + 1}/{len(grid)}", flush=True)
    ready = [json.loads(p.read_text()) for p in files if p.exists()]
    if len(ready) < len(grid):
        print(f"{len(ready)} of {len(grid)} cost settings are there")
        return False
    data = {label: [np.array(r[label]) for r in ready] for label in ready[0]}
    return check_fig4(data, f"{code} code, {goals} goals x {len(grid)} cost settings", compare_with_paper)


def check_fig4(data, title, compare_with_paper=True):
    """Checks A1 to A3. With compare_with_paper=False only the order of the batch sizes (A1) counts."""
    sys.path.insert(0, str(FIGS))
    curves = importlib.import_module("reproduce_fig4_hparam").aggregate_final(data)
    print(f"\nFig. 4, relative merit, {title}")
    print(f"{'M':>12} {'iter 1':>8} {'iter 20':>8} {'iter 100':>9} {'paper, iter 100':>16}")
    for label in sorted(curves, key=lambda x: int(x.split()[0])):
        c = curves[label]
        print(f"{label:>12} {c[1]:8.3f} {c[min(20, len(c) - 1)]:8.3f} {c[-1]:9.3f} {PAPER_FIG4_END[label]:16.3f}")
    one = curves["1 (ρ=1e-1)"]
    end = {k: float(v[-1]) for k, v in curves.items()}
    if not {"2", "8", "32", "64", "128"} <= set(end):
        return False
    many = ("32", "64", "128")
    order = [("A1 larger batches end lower: 1 > 2 > 8 > each of 32, 64, 128",
              end["1 (ρ=1e-1)"] > end["2"] > end["8"] > max(end[m] for m in many))]
    against_paper = [
        ("A2 iteration 100 near the paper: M=128 within 0.07, M=1 within 0.12",
         abs(end["128"] - 0.17) <= 0.07 and abs(end["1 (ρ=1e-1)"] - 0.375) <= 0.12),
        ("A3 M = 32, 64, 128 reach the final merit of the single solve within 20 iterations",
         all(curves[m][20] <= one[-1] for m in many)),
    ]
    if compare_with_paper:
        return report(order + against_paper)
    for label, ok in against_paper:
        print(f"[info]  {'met    ' if ok else 'not met'}  {label} (not counted)")
    return report(order)


def fig5(forces="20,40,60,80", batches="1,8,32,128"):
    run_script("reproduce_fig5_disturbance.py", "--forces", forces, "--batch-sizes", batches)
    grid = load("fig5_disturbance.pkl")["grid"]
    sizes = [int(b) for b in batches.split(",")]
    print("\nFig. 5, mean tracking error in cm (total joint velocity in rad/s), fixed pacing")
    print(f"{'force':>6} " + " ".join(f"{'M=' + str(m):>14}" for m in sizes))
    for force, row in grid.items():
        print(f"{force:6.0f} " + " ".join(
            f"{100 * row[m]['track_err']:6.2f} ({row[m]['joint_vel']:5.2f})" for m in sizes))
    err = {f: {m: row[m]["track_err"] for m in sizes} for f, row in grid.items()}
    many = [m for m in sizes if m > 1]
    return report([
        ("B1 every batched error is below the single solve at every force",
         all(e[m] < e[1] for e in err.values() for m in many)),
        ("B2 at 80 N the single solve has at least 1.5 x the error of M=32",
         err[80.0][1] >= 1.5 * err[80.0][32]),
        ("B3 as in the authors' refresh: M >= 8 at most 3 cm, M=1 at 80 N 7 to 13 cm",
         all(e[m] <= 0.03 for e in err.values() for m in many) and 0.07 <= err[80.0][1] <= 0.13),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("fig4", "fig5"))
    parser.add_argument("--goals", type=int, default=10, help="Fig. 4: random goals per cost setting")
    parser.add_argument("--code", choices=("current", "paper"), default="current", help="Fig. 4: which solver")
    parser.add_argument("--forces", default="20,40,60,80")
    parser.add_argument("--batches", default=None)
    parser.add_argument("--shard", default="0/1", help="Fig. 4: k/n, only every n-th cost setting")
    args = parser.parse_args()
    if args.figure == "fig4":
        ok = fig4(args.goals, args.batches or "2,8,32,64,128",
                  tuple(int(v) for v in args.shard.split("/")), args.code)
    else:
        ok = fig5(args.forces, args.batches or "1,8,32,128")
    print(f"[{args.figure}] {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
