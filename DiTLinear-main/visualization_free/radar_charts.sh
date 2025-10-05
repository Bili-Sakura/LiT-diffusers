set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-0-197 \
    --job-name=bar_charts \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_free/radar_charts.py