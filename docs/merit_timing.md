# Kernel launch defaults

The merit kernel runs at a block size of 64 threads, and 32 on the Jetson architectures
sm_72 and sm_87. `GATO_MERIT_THREADS` overrides it at build time, and results are
bit-identical at any size. `GATO_MERIT_FUSED=1` evaluates the line-search candidates in one
block per knot. It is off by default, and its results are bit-identical too.
`examples/benchmarks/merit_fusion_timing.py` measures both on your hardware, and the
[rows behind the default](../examples/benchmarks/data/merit_timing/merit_timing_20261022.jsonl)
are in the repository.

On a fixed base the default linear solver is the direct solve from 256 knots
(`gato.linsys_autotune.BDSV_HORIZON`) and the per-step policy below that. The rule comes
from a Jetson AGX Orin sweep by Felix Mueh on the Indy7 at batches 1, 4 and 16, cold and
warm, where the direct solve beat PCG from 256 knots and was about three times faster at
512. On an RTX 5090 the same protocol on GATO 0.2.3, run on two nights, gave the same rule
both times: the direct solve was faster from 256 knots at every batch from 1 to 256, and
from 128 knots at batch 4 and above. The two linear solvers do not return identical iterates, and these comparisons apply
no common accuracy test.
