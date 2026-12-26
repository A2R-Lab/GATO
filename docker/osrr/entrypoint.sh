#!/bin/bash
# Commands of the image. Every experiment writes its data to $OUT_DIR.
set -euo pipefail
cmd="${1:-demo}"
[ "$#" -gt 0 ] && shift
here=/workspace/docker/osrr
case "$cmd" in
  demo)        exec python "$here/demo.py" "$@" ;;
  fig4|fig5)   exec python "$here/figures.py" "$cmd" "$@" ;;
  fig7)        exec python "$here/pickplace.py" --code current "$@" ;;
  table1)      cd /paper && exec python "$here/pickplace.py" --code paper "$@" ;;
  summary)     exec python "$here/pickplace.py" --code current --summary "$@" ;;
  fig3)        exec python examples/paper-figures/reproduce_fig3_fair.py "$@" ;;
  sweep)       exec python examples/benchmarks/sweep_batch_iiwa_fig8.py "$@" ;;
  cpu-check)   source examples/benchmarks/baselines/sqpcpu_env.sh
               exec "$GATO_CPU_PYTHON" examples/benchmarks/baselines/check_cpu_baseline.py ;;
  cpu)         source examples/benchmarks/baselines/sqpcpu_env.sh
               exec "$GATO_CPU_PYTHON" examples/benchmarks/baselines/track_iiwa_fig8_bt.py "$@" ;;
  *)           exec "$cmd" "$@" ;;
esac
