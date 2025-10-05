set -x

srun -p eval \
    --job-name=1_latency_dit-b4 \
    --gres=gpu:1 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    python throughput.py --model DiT-B/4 --image-size 256 


