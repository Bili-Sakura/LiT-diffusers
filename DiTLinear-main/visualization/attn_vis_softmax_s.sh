set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d1_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0400000.pt'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_softmaxvis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED

