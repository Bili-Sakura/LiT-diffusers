set -x

srun -p llmeval \
    -x SH-IDC1-10-140-0-197 \
    --job-name=latency_macs \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_free/latency_macs.py