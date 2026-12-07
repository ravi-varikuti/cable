#!/usr/bin/env bash
# Run the six tether cases + validation in parallel (one core each), then plots and web data.
# needs: pip install "jax[cpu]" numpy scipy matplotlib   (ffmpeg for the MP4s)
set -e
cd "$(dirname "$0")"
mkdir -p logs results_tether
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for c in case1 case2 case3; do for m in damped undamped; do
  python3 run_tether.py $c $m > logs/tether_${c}_${m}.log 2>&1 &
done; done
python3 validate_tether.py > logs/validate.log 2>&1 &
wait
python3 plot_tether.py
python3 export_web_tether.py
echo "done: results_tether/, figures_tether/, web_tether/data.json"
