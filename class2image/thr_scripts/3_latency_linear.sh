set -x

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-S/2 --image-size 256 

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-B/2 --image-size 256 

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-L/2 --image-size 256 

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-XL/2 --image-size 256 


srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-S/2 --image-size 256 

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-B/2 --image-size 256 

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-L/2 --image-size 256 

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-238 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-XL/2 --image-size 256 