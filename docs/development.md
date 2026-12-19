# Development

## Set up

`./tools/install.sh --test --dev` creates the project-local `.venv` with the pinned
`grid-rbd` wheel, Pinocchio, MuJoCo, SciPy, gymnasium, pytest and pytest-gpu-proof. Use that
`.venv` for tests, receipts and timing. `--examples` adds the plotting, visualization and
notebook stack, and `--all` installs everything.

GRiD and GLASS arrive through one released wheel, `grid-rbd`, pinned to an exact version in
`pyproject.toml` and `python/gato/_grid.py`. GATO refuses any other installed version, so it
does not share an environment with a different GRiD. After changing the pin, run
`python tools/regen_grid.py` and `pytest test/test_codegen.py`. The generated
`gato/dynamics/<robot>/grid.cuh` must regenerate byte-identically and is never edited by
hand. Then rebuild the modules.

## Build

A module is compiled per robot, horizon and variant into
`python/gato/bsqpN{N}_{robot}[_fc|_eh|_rk4].so`. The batch size is a runtime argument.

```bash
MODULES="indy7:8,16;go2:16:fc" JOBS=1 ./tools/build.sh   # explicit robot:N[:variant] list
./tools/build.sh --profile receipt                       # exactly test/receipt_modules.txt
./tools/build.sh --clean                                 # wipe build/ and reconfigure
```

`PLANT`, `KNOTS`, `ARCH` and `JOBS` (default 4) are environment overrides. `ARCH` is the CUDA
architecture and defaults to the local GPU. A module built for another architecture can
still load and run through the JIT with rounding-level differences, so the bitwise goldens
fail. It is not a build error. Every translation unit includes the whole generated dynamics header, and
one Go2 compile peaks near 7 GB of RAM, so cap the jobs. On a shared machine run builds and
tests in a memory-capped scope:

```bash
JOBS=1 systemd-run --user --scope -p MemoryMax=36G -p MemorySwapMax=0 --same-dir --quiet \
  ./tools/build.sh --profile receipt
```

`gato.build(...)` reconfigures `build/` for its own request, so rerun your usual configure
after it or give it a `build_dir=`. CMake caches `MODULES`: run `./tools/build.sh --clean`,
or pass `-DMODULES=""` to `cmake` directly, when returning to a `PLANT` by `KNOTS` build.
After editing native sources, configure again before building. A module's source identity
is stamped at configure time, and a module with a stale one is refused at load.

| Setting | Read at | Effect |
|---|---|---|
| `GATO_MERIT_THREADS` | Build: `-DGATO_MERIT_THREADS=` for CMake, the environment for `gato.build` and for compiles from a wheel. `tools/build.sh` does not forward it | Block size of the merit kernel, a multiple of 32. The default is 64, and 32 on sm_72 and sm_87 (Jetson) |
| `GATO_ID_GRAD_SPILL` | The environment, for `register_robot` and first-use compiles from a wheel only | `1` keeps the scratch pool of the inverse-dynamics gradient in global memory, `0` in shared memory. Unset, the module decides by what fits. `1` is refused on floating-base, contact-force and `rk4` modules |
| `GATO_MERIT_FUSED=1` | Run time | One merit block per knot for all line-search candidates |

Results are bit-identical under all three.

## From a wheel

The wheel ships GATO's sources and no compiled module. `gato.register_robot` generates a
robot's headers into the cache (`GATO_CACHE_DIR`, by default `~/.cache/gato`), and the first
`BSQP` for a horizon compiles its module there with `nvcc`, without CMake. The cache key
covers the robot, horizon, variant, GATO's native sources and the toolchain, so any change
is a rebuild and never a stale binary. A module in `python/gato/` wins over a cache module of
the same name.

## Tests

```bash
pytest -m "not gpu"           # host only: packaging, math, code generation
pytest -m "gpu and not slow"  # solves, determinism, shapes, controller, constraints
pytest                        # adds the slow GPU tests: a build and the kernel harnesses
```

`test/test_parity_golden.py` solves fixed problems on every receipt module and compares the
plans, merits and iteration counts bitwise against `test/golden/`. A golden that moves means
something changed. Find the cause first with the numerical tests
(`test_dynamics_fingerprint.py`, `test_f_ext.py`, `test_exact_hessian.py`,
`test_rowgroups.py`), then rebaseline with `GATO_GOLDEN_REBASELINE=1` and say why in the
commit message. `test/test_kernel_gates.py` builds and runs the standalone
kernel harnesses in `test/cuda/`. A skip fails the receipt and CI (`test/expected_skips.txt`
is empty), so treat a missing dependency as a broken environment. After a change to a
kernel's shared memory, also run a solve under `compute-sanitizer --tool racecheck`.

## Signed receipt

GPU testing is recorded as a signed
[pytest-gpu-proof](https://github.com/A2R-Lab/pytest-gpu-proof) receipt, `gpu-proof.json`,
produced on a GPU machine and verified in CI without one. Its fingerprint covers `gato`,
`python`, `test`, `tools`, `examples`, the build configuration and the CI workflows. A change
there needs a new receipt before a push. A change to `docs/` or the README does not. A
receipt expires after 30 days.

1. Commit the source. The tree must be clean.
2. Build the receipt modules: `./tools/build.sh --profile receipt`.
3. Run `PYTHON=.venv/bin/python ./test/run_gpu_proof.sh`. It runs the whole suite and writes
   `gpu-proof.json`.
4. Verify as CI does:
   ```bash
   .venv/bin/gpu-proof verify --receipt gpu-proof.json --repo . \
     --policy test/gpu-proof-policy.yaml --expected-skips test/expected_skips.txt --require-gpu
   ```
5. Commit `gpu-proof.json` on its own and push when authorized.

Never edit a signed receipt.

## Documentation and the project page

The documentation site, <https://a2r-lab.org/GATO/docs/>, is built from this repository's
markdown by `docs/site/build.py` and deployed on pushes to `main`. Build it locally with
`pip install -e ".[docs]"` and `python docs/site/build.py`. `test/test_docs_site.py` runs
the same build with warnings as errors, so a dangling link fails the suite.

The project page, <https://a2r-lab.org/GATO/>, lives on the `gh-pages` branch, and every push
to it republishes the site:

```bash
git worktree add /tmp/gato-site origin/gh-pages -b site-edit
python3 -m http.server 8766 --directory /tmp/gato-site      # preview
cd /tmp/gato-site && git commit -am "Describe the change" && git push origin site-edit:gh-pages
```

## Timing

Timing needs an idle machine and a declared quiet window. Nothing in the build or the test
suite measures performance. `examples/benchmarks/run_timing_handoff.sh` refuses to run
without `GATO_QUIET_WINDOW=1`, a clean tree and a committed receipt, and it takes the lock
`/tmp/a2rlab-timing.lock`. `--dry-run` prints the plan. Do not compile or run heavy CPU work
while a timing run is in flight, and do not quote numbers from a shared machine.

## Releasing to PyPI

`.github/workflows/publish.yml` is the only upload path, through PyPI trusted publishing. It
builds the wheel and sdist, checks the installed wheel without a GPU, and uploads to
TestPyPI and, for a `v*` tag, to PyPI. Each upload waits behind an environment that a
maintainer approves by hand.

1. Bump `version` in `pyproject.toml` and `python/gato/__init__.py`, date the changelog entry
   and commit. The bump changes the receipt fingerprint.
2. Produce the signed receipt at that commit and merge to `main`.
3. Run the controller replay in correctness mode. It checks that the NumPy, PyTorch and JAX
   paths return the same plans on the five arms:
   `python examples/benchmarks/controller_replay.py --mode correctness --out <new path>`.
4. Rehearse with `workflow_dispatch`. On a GPU machine, download that exact candidate with
   `pip download --no-deps --index-url https://test.pypi.org/simple/ "gato-mpc==<version>"`,
   install the wheel into a clean environment and run
   `python -I tools/check_installed_package.py --work /tmp/gato-smoke --gpu`.
5. Push the tag `v<version>` and approve `testpypi`. TestPyPI skips a version it already
   holds, so compare the hash of its wheel with `SHA256SUMS.txt` from the tag's build before
   approving `pypi`. Then write the GitHub release from the changelog.
