# Kernel launch defaults

Two defaults in the code rest on measurements. Results are bit-identical at any setting of
either.

The merit kernel runs at a block size of 64 threads, and 32 on the Jetson family. On an RTX
5090 a block of 64 made the merit launch two to four times faster than the largest block the
robot's dynamics would use, at batches 8 and 16, and the whole solve 15 to 25% faster.
`GATO_MERIT_THREADS` overrides it. Fusing the line-search candidates into one block per knot
(`GATO_MERIT_FUSED=1`) was slower in every condition measured and is off.

On a fixed base the default linear solver is the direct solve from 256 knots
(`gato.linsys_autotune.BDSV_HORIZON`) and the per-step policy below that. On a Jetson AGX
Orin the direct solve grew linearly with the horizon and beat PCG from 256 knots at every
batch size, by about three times at 512 knots (measurements by Felix Mueh). The same sweep
has not been run on a large GPU, where the crossover may sit elsewhere.
