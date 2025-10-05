set -x

srun -p llmeval \
    -w SH-IDC1-10-140-1-51 \
    --job-name=r4_gpumem_linear_models \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python gpumem/gpumem_linear_batch_models.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 1280 