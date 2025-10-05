set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l49_train_dits2-256-in1k/004-DiT-S-2/checkpoints/0400000.pt'

srun -p Gveval-S1 \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_26vis_free.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED 


srun -p Gveval-S1 \
    -x SH-IDC1-10-140-0-201 \
    --job-name=cosine_similarity \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_free/cosine_similarity.py 