set -x

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 256
    
srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 512

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1024

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1280
    
srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1536

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1792

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 2048 