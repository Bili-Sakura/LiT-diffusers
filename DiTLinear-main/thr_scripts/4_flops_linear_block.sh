set -x

srun -p Gveval-S1 \
    --job-name=4_flops_linear_block \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=spot \
    python flops_linear_block.py > /mnt/petrelfs/wangjiahao/DiTLinear/latency_results/flops_linear_block.txt 
