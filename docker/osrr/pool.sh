#!/bin/bash
# pool.sh fig7|table1 [options]: collect one pool with three processes, then print its table.
set -euo pipefail
cmd="$1"; shift
here=/workspace/docker/osrr
for k in 0 1 2; do
  "$here/entrypoint.sh" "$cmd" "$@" --shard "$k/3" | grep --line-buffered '^scenario' &
done
wait
exec "$here/entrypoint.sh" "$cmd" "$@" --summary
