set -x

srun -p Gveval-S1 \
    --job-name=2_latency_diff-b2 \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_diff.py --model DiT-B/2 --image-size 256 


srun -p Gveval-S1 \
    --job-name=2_latency_diff-s2 \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_diff.py --model DiT-S/2 --image-size 256 
