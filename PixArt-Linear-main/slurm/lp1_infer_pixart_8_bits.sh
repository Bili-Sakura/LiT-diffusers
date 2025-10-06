set -x

srun -p gvembodied \
    --job-name=infer-pixart-8-bits \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python app/infer_pixart_8_bits.py


