#!/usr/bin/env bash
# Actuated runs: four base paths x {damped, undamped}, 20 s each, one core per run.
set -e
cd "$(dirname "$0")"
mkdir -p logs results_actuated
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for c in straight serpentine circle figure8; do for m in damped undamped; do
  python3 run_actuated.py $c $m 20 > logs/act_${c}_${m}.log 2>&1 &
done; done
wait
echo done
