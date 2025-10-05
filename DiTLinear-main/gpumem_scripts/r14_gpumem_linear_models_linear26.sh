set -x

srun -p llmeval \
    -w SH-IDC1-10-140-1-51 \
    --job-name=r14_gpumem_linear_models_linear26 \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python gpumem/gpumem_linear_batch_models_linear26.py --single-gpu-batch-size 1 --model DiT-S/2 --image-size 2048 