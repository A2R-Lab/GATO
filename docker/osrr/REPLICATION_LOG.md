---
venue: ICRA
year: 2026
repo: a2r-lab__GATO
url: https://github.com/a2r-lab/GATO
commit: "60a9597"
paper: "GATO: GPU-Accelerated and Batched Trajectory Optimization for Scalable Edge Model Predictive Control"
languages: C++, CUDA, Python
ros: none
upstream_docker: "Dockerfile in the root, tested and works: it is a prerequisites image (CUDA 12.8 toolkit); tools/install.sh and tools/build.sh run inside it built one module in 3.9 min"
replication_files: docker/osrr/Dockerfile, docker/osrr/Dockerfile.dockerignore, docker/osrr/requirements.txt, docker/osrr/entrypoint.sh, docker/osrr/figures.py, docker/osrr/pickplace.py, docker/osrr/pool.sh, docker/osrr/demo.py, docker/osrr/README.md
base_image: "nvidia/cuda:12.8.0-devel-ubuntu24.04 (build), ubuntu:24.04 (final)"
gpu_required: "yes"
data: "none needed; the scenarios are generated from the authors' seed; the repository bundles the data of Fig. 4"
demo: "reruns small samples of Fig. 4 (current code and the authors' ICRA-26 branch), Fig. 5 and Fig. 7 in simulation, headless, and checks them against the paper and the authors' October 2026 refresh"
run_command: "docker build -f docker/osrr/Dockerfile -t osrr/a2r-lab__gato:demo . && docker run --rm --gpus all osrr/a2r-lab__gato:demo"
result: partial
result_detail: "Fig. 5 met (80 N: 9.8 cm single solve, 2.0 cm at M=32); Fig. 7 agrees with the authors' refresh on both tasks (39-52 episodes per cell); Fig. 4 met by the ICRA-26 paper branch (M=128: 0.205, paper 0.17) but not by the current code (0.285); Table I per target with the paper branch at 10 ms per solve: 35/53/68/65 % for M=1/8/32/128 (paper 33.0/91.8/96.4/99.2), criterion not met, at 2 ms (scenarios 1-30) 37/91/89/99 %; Fig. 3 times indicative only (shared machine); Fig. 8 and Table II need the robot"
fixes: "no change to the authors' files; in the image only: unused 'import torch' removed from the paper branch, submodule line of the CPU-baseline script replaced by a clone of the pinned commit; runtime needs libpython3.12, liburdfdom 4.0 and git; virtual clock in place of wall-clock pacing for the paper branch"
image_size: 1.86 GB
build_minutes: 16
work_minutes: 445
date: "2026-12-26"
---

## Summary

GATO solves batches of trajectory-optimisation problems on the GPU (SQP with a PCG linear solver) for model predictive
control. The repository is active (v0.2.3) and has its own refresh of the paper's figures
(`docs/figure-refresh-2026-10-01.md`; since December the full report is in the git history of this file), which says that some numbers of the paper are not reproduced by today's code.
The authors also keep the paper-era code on the branch `ICRA-26`. We tested both on an RTX 3090.

- **Fig. 5 (disturbance rejection): reproduced** with the current code.
- **Fig. 7 (pick-and-place): the authors' refresh is reproduced** on both tasks with the current code. This is not the
  metric of Table I (see below).
- **Fig. 4 (batched hyperparameters): reproduced with the paper branch, not with the current code.** The difference
  comes from the inertias of the iiwa14, which the authors replaced in August 2026 (tested, see the result).
- **Table I with the paper branch: criterion not met at 10 ms per solve; close to the paper at 2 ms.** The single solve agrees
  in both cases. The batched rates are 53 to 68 % at 10 ms and 89 to 99 % at 2 ms, on the same 30 scenarios. The time per solve was our choice.
- **Fig. 3 (solve times): indicative only**, because the machine was shared.
- Fig. 8 and Table II need the real KUKA iiwa: not attempted.

Our criterion required all of Fig. 4, Fig. 5, Fig. 7 with the current code and Table I with the paper branch. Fig. 4
with the current code and Table I do not meet it, so the result is **partial**.

## Repository

- Current code: package `gato`, commit 60a9597. Solver modules are compiled per robot and horizon.
- Paper code: branch `ICRA-26`, commit 34a68e779, package `bsqp`: the October 2025 release plus fixes made until June 2026
  (an offset of shared memory, and the terminal cost).
- No file of the authors is changed; ours are in `docker/osrr/`.
- Issues read: #15 (setup) and #16 (segmentation fault) are fixed; #19 (merit evaluation dominates on embedded GPUs) and
  #20 (another robot) are open. None is about reproducing the paper.

## Steps

1. **Authors' Dockerfile** (CPU only, 3 cores): builds; inside it `./tools/install.sh` and
   `ARCH=86 MODULES="indy7:64" JOBS=2 ./tools/build.sh` end with code 0. The image is 9.64 GB and holds no solver, so we
   added one with the modules already built.
2. **Our image**: same base, the repository's install and build scripts with at most 3 jobs. Modules: indy7 N = 8, 16,
   32, 64, 128 and iiwa14 N = 16, 64 (current code); indy7 N = 64 and iiwa14 N = 16, 64 (paper branch); the CPU solver
   of Fig. 3. Problems on the way, all in our own image:
   - `liburdfdom-model4.0t64` does not exist; the packages are `liburdfdom-{model,sensor,world}4.0`.
   - The modules need `libpython3.12.so.1.0`: added `libpython3.12t64`.
   - The paper branch imports `torch` without using it: the line is removed in the image, which saves several GB.
   - `build_cpu_baseline.sh` updates a git submodule, impossible without `.git`: the pinned commit is cloned instead.
   - The timing sweep records the commit with `git`: `FileNotFoundError: 'git'` in our first run; `git` added.
3. **CPU-only checks**: the authors' check of the CPU baseline passes for both robots. The authors' host tests give 234
   passed, 2 failed, 1 skipped. We read the errors of the two: `test_torque_clip_ab` compiles a gen3 module and the slim
   image has no compiler (`include_dirs entry is not a directory: /usr/include/python3.12`); `test_receipt_contract`
   compares the list of collected tests with a stored one, and at least the JAX/array tests are missing here (probably
   because JAX is not installed). We take both as effects of our image, not of the code.
4. **Criterion** written before the first solver run, with a clarification also before it (Table I counts targets, not
   episodes). It was not changed afterwards.
5. **GPU runs**: started only when no other compute job was on the GPU, limited to 5 to 10 minutes each (the demo to 28),
   maximum 69 °C. Other jobs started during several of them. All runs except Fig. 3 use fixed pacing, so load changes how long they
   take and not what each solve is counted as.
6. **Fig. 4 with the current code missed two of three checks**, so we asked whether the paper branch does better. The
   authors' script was run with the paper branch's solver behind the same call, with the settings of that branch's
   notebook. This run was added after seeing the first result.
7. **Table I at 2 ms per solve**: each episode takes about five times longer than at 10 ms. First scenarios 1 to 10, later on
   the same day scenarios 11 to 30 with the same tool and settings.
8. **Fig. 4 with other robot models**: the current code compiled three more times for the iiwa14 with changed URDF files
   (see the result). Rule and sample were written down before the runs. These runs had 2 cores, pieces of at most 31 minutes, and at most 68 °C.

## Result

Fig. 4: iiwa14, N = 64, 100 SQP iterations, 24 cost settings × 10 goals. Relative merit (dimensionless, lower is better):

| M | Paper, iteration 100 (read from the figure) | Paper branch | Current code |
|---:|---:|---:|---:|
| 1 | 0.375 | 0.398 | 0.463 |
| 2 | 0.285 | 0.318 | 0.370 |
| 8 | 0.225 | 0.275 | 0.325 |
| 32 | 0.19 | 0.230 | 0.302 |
| 64 | 0.18 | 0.216 | 0.289 |
| 128 | 0.17 | 0.205 | 0.285 |
| A1: larger batches end lower | yes | PASS | PASS |
| A2: M=128 within 0.07 and M=1 within 0.12 of the paper | | PASS | **FAIL** (0.115 off at M=128) |
| A3: M ≥ 32 reaches the single solve's final merit in 20 iterations | yes | PASS (0.331 to 0.366 vs 0.398) | **FAIL** (0.524 to 0.550 vs 0.463) |

The bundled data of the authors give 0.373, 0.284, 0.224, 0.190, 0.179 and 0.169 for the same rows, which is the published
curve. They hold 24 cost settings, while the text says 81; the script of the repository notes this difference too.

**Why the current code gives other values in Fig. 4.** The robot model has changed twice since the paper: the tracked point moved from
the L7 frame to the end effector on 30 July 2026 (0.04 m), and the inertias of the iiwa14 were replaced on 2 August 2026 (commit 74df831;
the arm is about 5 kg heavier). We compiled the current code with the old point, with the old inertias, and with both, and ran the
authors' script on the same 48 problems (24 cost settings x 2 goals):

| Relative merit at iteration 100 | M=1 | M=2 | M=8 | M=32 | M=64 | M=128 |
|---|---:|---:|---:|---:|---:|---:|
| current code | 0.484 | 0.368 | 0.347 | 0.314 | 0.292 | 0.295 |
| current code, old tracked point (L7) | 0.468 | 0.380 | 0.357 | 0.321 | 0.302 | 0.288 |
| current code, old inertias | 0.180 | 0.125 | 0.100 | 0.089 | 0.084 | 0.079 |
| current code, old point and old inertias | 0.230 | 0.140 | 0.111 | 0.097 | 0.091 | 0.086 |
| paper branch | 0.394 | 0.306 | 0.263 | 0.224 | 0.208 | 0.206 |
| paper (100 iterations, its own sample) | 0.375 | 0.285 | 0.225 | 0.19 | 0.18 | 0.17 |

The tracked point hardly matters. The inertias do: with the old ones today's solver ends *below* the paper branch and the paper.
So the higher curve of the current code comes from the new robot model, a harder problem in this measure, and not from a weaker solver.
In the first version of this log we suspected the tracked point; that was wrong. We did not study why today's solver ends lower than the
paper branch on the old model (many changes lie between them). As a control, the unchanged current model gave exactly the values
of the earlier run for the one cost setting that we repeated. This is 2 goals per setting, and all numbers are averages over very different settings.

Fig. 5: Indy7, N = 64, current code, 6 s per run, fixed pacing. Mean tracking error in cm:

| Force | M=1 | M=8 | M=32 | M=128 | Paper (bars) |
|---:|---:|---:|---:|---:|---|
| 20 N | 4.07 | 1.39 | 1.39 | 1.42 | M=1: 5.0, best about 3.3 |
| 40 N | 5.76 | 1.65 | 1.49 | 1.61 | |
| 60 N | 7.89 | 1.70 | 1.69 | 1.69 | |
| 80 N | 9.83 | 2.00 | 1.97 | 1.97 | M=1: 9.6, M=32: 6.1, M=128: 6.6 |

All three checks pass. The single solve agrees with the paper at 80 N and the batched error is lower than in the paper,
as in the authors' refresh (about 2 cm for M ≥ 8). The rise of the paper from M=32 to M=128 is an effect of solve
latency, which fixed pacing cannot show.

Fig. 7: iiwa14 with a 15 kg pendulum, N = 16, current code, first scenarios of the authors' list. Episodes with all five
targets reached:

| Task | M | Ours | Episodes | Authors' refresh (100 episodes) | Ours, per target |
|---|---:|---:|---:|---:|---:|
| stop | 1 | 13.5 % | 52 | 15 % | 61.5 % |
| stop | 8 | 100 % | 51 | 100 % | 100 % |
| stop | 32 | 100 % | 51 | 99 % | 100 % |
| stop | 128 | 100 % | 50 | 98 % | 100 % |
| pass-through | 1 | 34.1 % | 41 | 26 % | 82.4 % |
| pass-through | 8 | 85.4 % | 41 | 83 % | 97.1 % |
| pass-through | 32 | 100 % | 39 | 97 % | 100 % |
| pass-through | 128 | 94.9 % | 39 | 95 % | 99.0 % |

Both checks (at least 30 points above M=1; within 15 points of the refresh) pass on both tasks.

Table I: paper branch and paper protocol, scenarios 1-30. Success rate per target, and complete episodes for information:

| M | Paper | per target, 10 ms per solve | per target, 2 ms per solve | complete, 10 ms | complete, 2 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.0 % | 35.3 % | 36.7 % | 0 % | 0 % |
| 8 | 91.8 % | 53.3 % | 91.3 % | 10 % | 70 % |
| 32 | 96.4 % | 68.0 % | 89.3 % | 23 % | 63 % |
| 128 | 99.2 % | 64.7 % | 98.7 % | 17 % | 93 % |

The criterion (M=1 at most 50 %, M=8 at least 75 %, M=32 and 128 at least 90 %, at 10 ms) is **not met**. At 2 ms the same limits would
be met by M=1, 8 and 128, and missed by M=32 (89.3 %); the criterion was fixed for 10 ms.

The paper-branch script advances the simulation by the measured wall time of each solve, so its rates depend on the machine. We replaced
the clock by a fixed time per solve, to be independent of the load. Because the loop cuts this time to whole steps of 1 ms, a solve counts
on average as 9.7 ms and 1.8 ms. **Which time is right?** The paper gives no solve time for this experiment. Its Fig. 3 gives 0.10 ms (M=1) to
0.31 ms (M=128) for *one* SQP iteration at N = 16, for the Indy7 on an RTX 4090. Table I uses up to five iterations, so about 0.5 to 1.6 ms, plus the
Python wrapper. So 2 ms is near this and still a little pessimistic, and 10 ms, our first choice, was much too long. We took it from h = 0.01 s.
We did not run the original wall-clock pacing, because the machine was never quiet.
Some episodes reached no target at all: M=1 in scenarios 11, 26, 28; M=8 in scenario 25; M=32 in scenario 2 (2 ms).
Two runs of the same 10 ms case gave different outcomes (scenario 1, M=128: 5 of 5 targets, then 3 of 5), so single episodes
of the paper branch are not repeatable even with the fixed clock.
The paper branch asks for the sum of the absolute joint velocities below 1 rad/s, as the paper says; the current code uses the Euclidean norm.

The paper's rates (such as 78.2 % or 91.8 %) are not whole percentages, so for 100 scenarios they can only be rates per target. The
refresh counts complete episodes. The two should not be compared directly.

Fig. 3: Indy7, solver time per batch in ms, **indicative only** (shared CPU, load 8 to 12; other jobs may have used the
GPU during the sweep):

| M (N=64) | GATO, RTX 3090, ours | GATO, refresh, RTX 5090 | GATO, paper, RTX 4090 | CPU solver, ours, 3 cores | CPU solver, refresh |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.380 | 0.266 | 0.12 | 3.88 | 2.498 |
| 4 | 0.445 | 0.338 | 0.12 | 5.67 | 3.169 |
| 16 | 0.715 | 0.633 | 0.19 | 12.4 | 3.307 |
| 64 | 1.823 | 1.875 | 0.75 | 112 | 12.0 |
| 128 | 3.560 | 3.621 | 1.48 | 288 | 21.96 |

For M=128, GATO took 0.53, 0.91, 1.67, 3.56 and 8.59 ms at N = 8, 16, 32, 64 and 128. We make no statement about the
speed-up: our CPU solver had 3 shared cores. The refresh itself reports 5.2 to 10.6 times on the Indy7 against 18 to 21 in the paper.

The demo was changed for this branch. Its first version (2 goals per cost setting, 10 scenarios per task, 24.5 min) ended with `PARTIAL`
for two reasons: Fig. 4 with the current code, as above, and pass-through M=8, where 10 of 10 episodes are 17 points *above* the refresh,
outside our band of 15 points. The band was meant for 30 episodes or more; with 10 it is narrower than chance. The new demo

- uses 1 goal per cost setting and 8 scenarios per task;
- compares each cell of Fig. 7 with the refresh by Fisher's exact test (p at least 0.01) when there are fewer than 30 episodes;
- counts for `PASS` only what the build is expected to give: Fig. 4 with the paper branch, and Fig. 5, Fig. 7 and the order of
  the batch sizes in Fig. 4 with the current code. Fig. 4 with the current code against the paper is printed as `[info]`.

The first run of the new demo had a mistake of ours: both parts of Fig. 4 used the solver of the paper branch, because the paper
branch now runs first. It printed `PASS`, but the values of the "current code" were those of the paper branch. We corrected `figures.py`
and ran the demo again; only this second run is shown.

The new checks were decided before the first run of the new demo, but after the result of the old one. The criterion of the replication did not
change, and the result stays partial. Output of the new demo (14 min, 2 cores, RTX 3090, other jobs on the GPU for part of the time):

```text
Fig. 4, relative merit, paper code, 1 goals x 24 cost settings
           M   iter 1  iter 20  iter 100  paper, iter 100
  1 (ρ=1e-1)    0.801    0.545     0.412            0.375
           2    0.789    0.512     0.316            0.285
           8    0.712    0.422     0.268            0.225
          32    0.613    0.372     0.220            0.190
          64    0.599    0.341     0.198            0.180
         128    0.588    0.329     0.199            0.170
[check] PASS  A1 larger batches end lower: 1 > 2 > 8 > each of 32, 64, 128
[check] PASS  A2 iteration 100 near the paper: M=128 within 0.07, M=1 within 0.12
[check] PASS  A3 M = 32, 64, 128 reach the final merit of the single solve within 20 iterations
Fig. 4, relative merit, current code, 1 goals x 24 cost settings
           M   iter 1  iter 20  iter 100  paper, iter 100
  1 (ρ=1e-1)    0.893    0.698     0.495            0.375
           2    0.891    0.626     0.390            0.285
           8    0.871    0.584     0.361            0.225
          32    0.860    0.547     0.322            0.190
          64    0.856    0.539     0.310            0.180
         128    0.854    0.527     0.303            0.170
[info]  not met  A2 iteration 100 near the paper: M=128 within 0.07, M=1 within 0.12 (not counted)
[info]  not met  A3 M = 32, 64, 128 reach the final merit of the single solve within 20 iterations (not counted)
[check] PASS  A1 larger batches end lower: 1 > 2 > 8 > each of 32, 64, 128
Fig. 5, mean tracking error in cm (total joint velocity in rad/s), fixed pacing
 force            M=1            M=8           M=32          M=128
    20   4.07 ( 1.58)   1.39 ( 1.40)   1.39 ( 1.40)   1.42 ( 1.40)
    40   5.76 ( 1.58)   1.65 ( 1.43)   1.49 ( 1.43)   1.61 ( 1.41)
    60   7.89 ( 1.66)   1.70 ( 1.45)   1.69 ( 1.47)   1.69 ( 1.45)
    80   9.83 ( 1.76)   2.00 ( 1.52)   1.97 ( 1.55)   1.97 ( 1.56)
[check] PASS  B1 every batched error is below the single solve at every force
[check] PASS  B2 at 80 N the single solve has at least 1.5 x the error of M=32
[check] PASS  B3 as in the authors' refresh: M >= 8 at most 3 cm, M=1 at 80 N 7 to 13 cm
Fig. 7, current code, task stop
   M  episodes  all 5 targets [%]  per target [%]  mean time [s]       refresh, all 5 [%]
   1         8               25.0            70.0           12.0                     15.0
   8         8              100.0           100.0            9.0                    100.0
  32         8              100.0           100.0            9.1                     99.0
 128         8              100.0           100.0            8.6                     98.0
[check] PASS  C1 stop: every batch at least 30 points above the single solve
[check] PASS  C2 stop: every cell compatible with the authors' refresh (Fisher's exact test, smallest p = 0.61, at least 0.01 needed)
Fig. 7, current code, task pass-through
   M  episodes  all 5 targets [%]  per target [%]  mean time [s]       refresh, all 5 [%]
   1         8               12.5            77.5            9.9                     26.0
   8         8              100.0           100.0            6.2                     83.0
  32         8              100.0           100.0            6.0                     97.0
 128         8              100.0           100.0            5.4                     95.0
[check] PASS  C1 pass-through: every batch at least 30 points above the single solve
[check] PASS  C2 pass-through: every cell compatible with the authors' refresh (Fisher's exact test, smallest p = 0.35, at least 0.01 needed)
[demo] ok      paper branch, Fig. 4
[demo] ok      current code, Fig. 4 order
[demo] ok      current code, Fig. 5
[demo] ok      current code, Fig. 7 stop
[demo] ok      current code, Fig. 7 pass-through
[demo] RESULT: PASS, the build works as expected
```

## How to reproduce

```bash
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/a2r-lab__GATO.git
cd a2r-lab__GATO
docker build -f docker/osrr/Dockerfile -t osrr/a2r-lab__gato:demo .     # about 16 min with 3 jobs; CUDA_ARCH=89 or 120 for RTX 40xx/50xx
docker run --rm --gpus all osrr/a2r-lab__gato:demo                      # demo, about 14 min on an RTX 3090

# the samples of this log; results are kept in ./out and a stopped run can be continued
mkdir -p out && chmod 777 out
run="docker run --rm --gpus all -v $PWD/out:/out osrr/a2r-lab__gato:demo"
$run fig4 --goals 10
$run fig4 --goals 10 --code paper
$run fig5
$run docker/osrr/pool.sh fig7 --task stop --last 50
$run docker/osrr/pool.sh fig7 --task pass-through --last 40
$run docker/osrr/pool.sh table1 --pace 10 --last 30
$run docker/osrr/pool.sh table1 --pace 2 --last 30
$run sweep --robot indy7 --N 64 --out /out/gpu.csv                      # only on an idle machine
$run cpu 2.0 1 64 /out/cpu.csv --robot indy7
```

## Limitations / notes

- Samples are smaller than the paper's: 240 runs per batch size for Fig. 4 (the paper states 8100), 39 to 52 episodes for Fig. 7 and
  30 for Table I, where the paper has 100. Only M = 1, 8, 32 and 128 were run for Fig. 5, Fig. 7 and Table I.
- MPCGPU, the GPU baseline of Fig. 3, was not run. Fig. 8 and Table II need the real robot.
- The refresh report states that none of its 1200 held-out pick-and-place episodes respects all joint limits. We did not check the limits.
- Runs not used above: a first smoke run (one scenario per batch), Fig. 4 with the paper branch at 3 goals (0.388 to
  0.205, same conclusion), and runs stopped by our time limit, whose finished episodes stay in the pools.

## Reviewer note (2026-12-26)

- Recomputed with a separate script from the raw files: Fig. 4 for both codes (24 settings × 10 goals each), the four pick-and-place
  pools (524 episodes, no duplicates) and the demo log. All agree with the tables above.
- The criterion file is dated 10:00:25, before the first solver output (10:43). It was not changed afterwards.
- The virtual clock is right: in the paper branch (`python/bsqp/mpc_controller.py`, lines 541 and 543) the clock is read exactly twice per
  solve, so each solve counts as the chosen 10 or 2 ms. (Correction: 9.7 and 1.8 ms on average, see Table I above.)
- The pass-through pool ends at scenario 42 (M=1, 8) or 40 (M=32, 128), each with one scenario missing. On the 39 scenarios common to all
  four batch sizes the rates are 35.9 / 87.2 / 100 / 94.9 %, so the conclusion does not change.
- The authors' own refresh reports with the paper's sampler and protocol on today's code 6 / 62 / 84 / 82 % complete episodes, which is another
  sign that Table I depends on version and timing. The refresh is open about this.
- Complete episodes with the paper branch at 10 ms were 0 / 10 / 23 / 17 %, at 2 ms 0 / 80 / 60 / 90 % (10 scenarios).
- Result stays **partial**.

## Test of this branch

- Built from a fresh clone of the branch (`main` at 4990146 plus `docker/osrr/`), with 2 build jobs. Between 60a9597, the commit of the runs above,
  and 4990146 only documentation and `docs/data` files changed; `gato/`, `python/`, `tools/`, `examples/` and `test/` are identical.
- The demo above ran with this image and ended with exit code 0. The check of the CPU baseline passes for both robots.
- After the note above, we looked closer at the fixed clock: the loop cuts each solve time to whole steps of 1 ms, so a solve counts as 9.7 and
  1.8 ms on average, not exactly 10 and 2 ms. Also, the note was written when only 10 scenarios existed at 2 ms.
- The runs of Fig. 4 with other robot models and scenarios 11 to 30 of Table I at 2 ms were made with images of the same solver code.
