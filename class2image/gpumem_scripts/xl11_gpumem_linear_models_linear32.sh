set -x

srun -p Gveval-S1 \
    -w SH-IDC1-10-140-0-165 \
    --job-name=xl11_gpumem_linear_models_linear32 \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python gpumem/gpumem_linear_models_linear32.py --model DiT-XL/2 --image-size 256 