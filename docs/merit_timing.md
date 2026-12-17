# Kernel launch defaults

The merit kernel runs at a block size of 64 threads, and 32 on the Jetson architectures
sm_72 and sm_87. `GATO_MERIT_THREADS` overrides it at build time, and results are
bit-identical at any size. `GATO_MERIT_FUSED=1` evaluates the line-search candidates in one
block per knot. It is off by default, and its results are bit-identical too.
`examples/benchmarks/merit_fusion_timing.py` measures both on your hardware, and the
[rows behind the default](../examples/benchmarks/data/merit_timing/merit_timing_20261022.jsonl)
are in the repository.

On a fixed base, `SolverParams.linsys` left unset is PCG below 256 knots and the direct solve
from 256 (`gato.linsys_autotune.BDSV_HORIZON`). `MPCController` adds its per-step policy
below 256, and neither applies while ADMM rows are active
([Conventions](consumer_contract.md#solve-interface)). The rule comes from a Jetson AGX Orin
sweep by Felix Mueh on the Indy7 at batches 1, 4 and 16, cold and warm, where the direct
solve beat PCG from 256 knots and was about three times faster at 512. On an RTX 5090, the
same comparison on GATO 0.2.3 at 32 to 384 knots and batches 1 to 256 agreed in two runs:
the direct solve was faster from 256 knots at every batch, and at 128 knots from batch 4.
The two linear solvers do not return identical iterates, and these comparisons apply no
common accuracy test.
