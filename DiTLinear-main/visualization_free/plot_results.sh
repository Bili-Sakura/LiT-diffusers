set -x

srun -p Gveval-S1 \
    --job-name=plot_results \
    --gres=gpu:0 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_free/plot_results.py