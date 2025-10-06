set -x

srun -p llmeval \
    --job-name=pixart-download \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python tools/download.py