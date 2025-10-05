set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-0-197 \
    --job-name=latency_macs_v100 \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_free/latency_macs_v100.py