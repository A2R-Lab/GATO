# Docker image with prebuilt modules and a headless demo

The `Dockerfile` in the repository root is a prerequisites image and stays as it is. This folder adds an image with the
solver modules already compiled, and scripts that rerun the simulated experiments of the ICRA 2026 paper without a
display. Results and their comparison with the paper: [REPLICATION_LOG.md](REPLICATION_LOG.md).

- `Dockerfile`: a build stage on `nvidia/cuda:12.8.0-devel-ubuntu24.04` (it runs `tools/install.sh --no-regen` and
  `tools/build.sh`), then an `ubuntu:24.04` stage with the results and `libcudart`. There is no CUDA toolkit at run time,
  so `gato.register_robot` and first-use compiles do not work inside it.
- `/workspace` in the image: the current code (package `gato`), modules indy7 N = 8, 16, 32, 64, 128 and iiwa14 N = 16, 64.
- `/paper`: the branch `ICRA-26` at 34a68e779 (package `bsqp`), modules indy7 N = 64 and iiwa14 N = 16, 64. Only the
  unused `import torch` is removed.
- `/workspace/.venv-cpu-baseline`: the CPU solver of Fig. 3 (`pysqpcpu`: OSQP with QDLDL).

## Build and run

```bash
docker build -f docker/osrr/Dockerfile -t osrr/a2r-lab__gato:demo .   # --build-arg CUDA_ARCH=89 or 120 for newer GPUs
docker run --rm --gpus all osrr/a2r-lab__gato:demo                    # demo, prints [demo] RESULT
```

| Command | What it runs |
|---|---|
| `demo` | small samples of Fig. 4 (both code versions), 5 and 7 (`GATO_DEMO_GOALS`, `GATO_DEMO_SCENARIOS`) |
| `fig4 --goals 10 [--code paper]`, `fig5` | the repository's scripts, checked against the paper (`figures.py`) |
| `fig7 --task stop --last 50` | pick-and-place, current code (`pickplace.py`) |
| `table1 --pace 2 --last 30` | the same task with the paper branch and the paper's protocol |
| `docker/osrr/pool.sh fig7 ...` or `table1 ...` | the same with three processes on one pool |
| `sweep --robot indy7 --N 64 --out /out/gpu.csv`, `cpu 2.0 1 64 /out/cpu.csv --robot indy7` | solve times; only on an idle machine |
| `cpu-check` | correctness of the CPU baseline, no GPU needed |

Mount a writable directory on `/out` to keep the data; episodes and Fig. 4 cost settings already there are skipped.

## Things to know

- **What the demo counts.** `PASS` needs: Fig. 4 with the paper branch as in the paper; Fig. 5 and Fig. 7 with the current
  code as in the authors' rerun of October 2026; and the order of the batch sizes in Fig. 4 with the current code. The
  end values of Fig. 4 with the current code differ from the paper, because the iiwa14 model has other inertias since
  August 2026 (see the log). They are printed as `[info]` and not counted.
- The demo runs 8 scenarios per task, so it compares with the rerun (100 scenarios) by Fisher's exact test. From 30
  scenarios on, `fig7` uses a band of 15 points.
- Fig. 4, 5 and 7 use fixed pacing: a busy GPU does not change them. Solve times need an idle GPU.
- The paper branch advances its simulation by the measured wall time of each solve. `--pace 2` counts every solve as
  2 ms instead; `--pace wall` is the original behaviour and depends on the machine.
- `table1` prints the success rate per target and per complete episode. The rates of Table I in the paper are not whole
  percentages, so with 100 scenarios they must be per target; the October 2026 rerun counts complete episodes.
