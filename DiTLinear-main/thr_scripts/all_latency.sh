set -x

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-S/2 --image-size 256 

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-B/2 --image-size 256 

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-L/2 --image-size 256 

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=3_latency_linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear.py --model DiT-XL/2 --image-size 256 


srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-S/2 --image-size 256 

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-B/2 --image-size 256 

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-L/2 --image-size 256 

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=4_latency_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_block.py --model DiT-XL/2 --image-size 256 



srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=4_flops_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python flops_linear_block.py > /mnt/petrelfs/wangjiahao/DiTLinear/latency_results/flops_linear_block.txt 



srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 256
    
srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 512

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1024

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1280
    
srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1536

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1792

srun -p llmeval \
    -w SH-IDC1-10-140-0-131 \
    --job-name=5_throughput_linear_batch \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python throughput_linear_batch.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 2048 